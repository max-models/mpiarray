"""Moving rows of data between ranks: particles, points, any per-item records.

`migrate` sends every row of some arrays to a destination rank, for example
each particle to the rank that owns its grid cell (see `Layout.owners`).
The arrays are sent as raw buffers (one ``Alltoallv`` each), on NumPy or
CuPy, without pickling. Given the ranks a row can go to (the neighbouring
subdomains), only those ranks exchange messages (``Neighbor_alltoallv`` on a
graph communicator), so a rank's cost does not grow with the number of ranks.
"""

from __future__ import annotations

import math
import operator
from typing import Any

import cunumpy as xp
import numpy as np
import scope_profiler as sp

from mpiarray._mpi import MPI, Comm, check_collective, default_comm
from mpiarray._profiling import PROFILE_TAGS

# The graph communicators of each communicator, by its symmetric neighbour tuple:
# id(communicator) -> (communicator, {neighbours: (graph, generation)}). Keeping one
# graph per neighbour set lets a step that alternates e.g. a halo exchange and a sparse
# migration reuse both graphs instead of freeing and recreating one every call. A
# generation is assigned by the collective creation, and all ranks check that they
# have the same generation, so changing one rank's neighbours rebuilds the graphs
# together rather than mixing topologies. The generation counters stay equal on every
# rank because every rank creates whenever any rank's graph is missing or stale.
_GRAPHS: dict[int, tuple[Any, dict[tuple[int, ...], tuple[Any, int]]]] = {}
_GENERATIONS: dict[int, tuple[Any, int]] = {}


def _neighbour_graph(comm: Comm, neighbours: tuple[int, ...]) -> tuple[Any, int] | None:
    """Return the cached graph and generation of ``comm`` for ``neighbours``, if any."""
    cached = _GRAPHS.get(id(comm))
    if cached is None or cached[0] is not comm:
        return None
    return cached[1].get(neighbours)


def _create_neighbour_graph(comm: Any, neighbours: tuple[int, ...]) -> tuple[Any, int]:
    """Create the graph communicator of ``neighbours``; collective on ``comm``."""
    graph = comm.Create_dist_graph_adjacent(
        list(neighbours), list(neighbours), reorder=False
    )
    current = _GENERATIONS.get(id(comm))
    generation = 1 if current is None else current[1] + 1
    _GENERATIONS[id(comm)] = (comm, generation)
    cached = _GRAPHS.get(id(comm))
    if cached is None or cached[0] is not comm:
        _GRAPHS[id(comm)] = (comm, {neighbours: (graph, generation)})
    else:
        cached[1][neighbours] = (graph, generation)
    return graph, generation


def _offsets(counts: list[int]) -> list[int]:
    """Return the start of each block of ``counts`` in a packed buffer."""
    return np.concatenate([[0], np.cumsum(counts[:-1], dtype=np.int64)]).tolist()


def _destination_order(host: np.ndarray) -> np.ndarray | None:
    """Return the stable permutation of ``host`` by destination, or None if it is sorted."""
    if host.size <= 1 or bool((host[1:] >= host[:-1]).all()):
        return None
    return np.argsort(host, kind="stable")


def _exchange(
    comm: Any,
    arrays: tuple[Any, ...],
    order: Any,
    send_rows: list[int],
    receive_rows: list[int],
    neighbour: bool,
) -> tuple[Any, ...]:
    """Send the rows of ``arrays`` in ``order``, ``send_rows`` to each peer, one call per array.

    ``order`` already lives on the arrays' backend (a device permutation on CuPy),
    or is None when the rows are already grouped by destination, so packing the
    send rows stays on the device and copies nothing when they are sorted.
    """
    total = sum(receive_rows)
    received = []
    for array in arrays:
        row = math.prod(array.shape[1:])
        send = xp.ascontiguousarray(array if order is None else array[order]).reshape(
            -1
        )
        recv = xp.empty(total * row, dtype=array.dtype)
        send_counts = [n * row for n in send_rows]
        receive_counts = [n * row for n in receive_rows]
        send_spec = (send_counts, _offsets(send_counts))
        receive_spec = (receive_counts, _offsets(receive_counts))
        receiving = xp.mpi.mpi_buffer(recv, send=False, recv=True)
        with xp.mpi.mpi_buffer(send) as sendbuf, receiving as recvbuf:
            call = comm.Neighbor_alltoallv if neighbour else comm.Alltoallv
            call([sendbuf, send_spec], [recvbuf, receive_spec])
        received.append(recv.reshape(total, *array.shape[1:]))
    return tuple(received)


def _input_problem(destinations: Any, arrays: tuple[Any, ...]) -> str | None:
    """What is wrong with the shapes of ``migrate``'s inputs, or ``None``."""
    if destinations.ndim != 1:
        return "destinations must be a 1-D array of ranks"
    count = int(destinations.shape[0])
    for array in arrays:
        if array.shape[:1] != (count,):
            return (
                f"an array of shape {tuple(array.shape)} does not have one row per "
                f"destination ({count})"
            )
    return None


def _host_counts(index: Any, bins: int, device: bool) -> np.ndarray:
    """Count the rows going to each bin on the host (the only data sent to the host)."""
    if device:
        return xp.to_numpy(xp.bincount(index, minlength=bins)).astype(np.int64)
    return np.bincount(index, minlength=bins).astype(np.int64)


@sp.profile("mpiarray.migrate", tags=PROFILE_TAGS)
def migrate(
    destinations: Any,
    *arrays: Any,
    comm: Comm | None = None,
    neighbours: Any = None,
) -> tuple[Any, ...]:
    """Send row ``i`` of every array to rank ``destinations[i]``.

    Collective. All arrays have one row per destination (their first axis);
    the other axes and the dtypes may differ between arrays but must agree
    across ranks. On return, every rank holds the rows sent to it, ordered by
    source rank and, within a source, in their original order.

    With ``neighbours``, the ranks this rank's rows usually go to (and that
    usually send to it, so the relation must be symmetric: ``a`` lists ``b``
    exactly when ``b`` lists ``a``; this rank itself is always included), the
    rows travel between neighbours only: a graph communicator over these
    edges (built on the first call, then kept until the neighbours change on
    any rank), ``Neighbor_alltoall`` of the counts and ``Neighbor_alltoallv``
    of the rows, so a rank talks to a few ranks however many there are. One
    small ``Allreduce`` per call checks that every destination is a neighbour;
    when a row goes farther on any rank, all ranks take the all-rank path for
    this call. Pass ``neighbours`` on every rank or on none.

    Args:
        destinations: The rank of each row, an integer array (NumPy or CuPy).
        *arrays: The arrays whose rows move together, NumPy or CuPy (or
            anything ``asarray`` takes); moved to the backend's device.
        comm: The communicator; default: ``MPI.COMM_WORLD`` (the serial
            stand-in without an MPI launcher).
        neighbours: The ranks rows usually go to (a sequence of ints);
            default: every rank.

    Returns:
        The received arrays, one per input array, in the same order, as the
        backend's arrays.

    Raises:
        ValueError: If a destination or a neighbour is not a rank, or an array
            does not have one row per destination. With ``neighbours``, an
            error on any rank raises on every rank.
    """
    comm = default_comm() if comm is None else comm
    size = comm.Get_size()
    destinations = xp.asarray(destinations)
    arrays = tuple(xp.asarray(array) for array in arrays)  # on the backend's device
    problem = _input_problem(destinations, arrays)
    device = xp.get_array_backend(destinations) == "cupy"
    host: np.ndarray | None = None
    if problem is None:
        if destinations.dtype.kind not in "iu":
            problem = (
                f"destinations must be integers (ranks), got dtype {destinations.dtype}"
            )
        elif device:
            if bool(xp.any((destinations < 0) | (destinations >= size))):
                problem = f"destinations must be ranks between 0 and {size - 1}"
            elif destinations.dtype != xp.int64:
                destinations = destinations.astype(xp.int64)
        else:
            host = np.asarray(xp.to_numpy(destinations), dtype=np.int64)
            if bool((host < 0).any() or (host >= size).any()):
                problem = f"destinations must be ranks between 0 and {size - 1}"
    peers: tuple[int, ...] = ()
    if neighbours is not None:
        # this rank is one of its own peers, so rows it keeps need no other path
        values: set[int] = set()
        bad_neighbour = False
        for rank_value in neighbours:
            if isinstance(rank_value, (bool, np.bool_)):
                bad_neighbour = True
                break
            try:
                values.add(int(operator.index(rank_value)))
            except TypeError:
                bad_neighbour = True
                break
        if bad_neighbour:
            if problem is None:
                problem = "neighbours must be integers (ranks)"
            peers = (comm.Get_rank(),)
        else:
            peers = tuple(sorted(values | {comm.Get_rank()}))
            if problem is None and (peers[0] < 0 or peers[-1] >= size):
                problem = f"neighbours must be ranks between 0 and {size - 1}"
    if size == 1:
        if problem is not None:
            raise ValueError(problem)
        return tuple(array.copy() for array in arrays)

    if problem is not None:
        order = xp.zeros(0, dtype=xp.int64) if device else np.zeros(0, dtype=np.int64)
    elif device:
        order = xp.argsort(destinations, kind="stable")
    else:
        assert host is not None
        order = _destination_order(host)
    check_collective(comm, "migrate")
    if neighbours is not None:
        cached = None if problem else _neighbour_graph(comm, peers)
        graph, generation = cached if cached is not None else (None, 0)
        if device:
            ranks = xp.asarray(peers, dtype=xp.int64)
            if problem is None:
                index = xp.minimum(xp.searchsorted(ranks, destinations), len(peers) - 1)
                inside = bool(xp.all(ranks[index] == destinations))
            else:
                index = None
                inside = True
        else:
            ranks = np.asarray(peers, dtype=np.int64)
            if problem is None:
                assert host is not None
                index = np.minimum(np.searchsorted(ranks, host), len(peers) - 1)
                inside = bool((ranks[index] == host).all())
            else:
                index = None
                inside = True
        # one reduction decides all four: a row goes beyond the neighbours
        # somewhere, a rank has no graph for its neighbours yet (all ranks then
        # create theirs together, as creating one is collective), a rank found an
        # input error (all ranks then raise instead of the others hanging), and
        # whether every rank's cached graph came from the same creation (the sum of
        # generations and their squares equal only when all generations match)
        flags = np.array(
            [
                0 if inside else 1,
                1 if graph is None else 0,
                0 if problem is None else 1,
                generation,
                generation * generation,
            ],
            np.int64,
        )
        comm.Allreduce(MPI.IN_PLACE, flags, op=MPI.SUM)
        if flags[2]:
            raise ValueError(problem or "migrate: an input error on another rank")
        same_generation = flags[1] == 0 and size * int(flags[4]) == int(flags[3]) * int(
            flags[3]
        )
        if not same_generation:
            graph, generation = _create_neighbour_graph(comm, peers)
        assert graph is not None
        if flags[0] == 0:
            send = _host_counts(index, len(peers), device)
            receive = np.zeros(len(peers), dtype=np.int64)
            graph.Neighbor_alltoall(send, receive)
            return _exchange(
                graph, arrays, order, send.tolist(), receive.tolist(), neighbour=True
            )
    if problem is not None:
        send = np.full(size, -1, dtype=np.int64)
    else:
        if device:
            counts_source = destinations
        else:
            assert host is not None
            counts_source = host
        send = _host_counts(counts_source, size, device)
    receive = np.zeros(size, dtype=np.int64)
    comm.Alltoall(send, receive)
    if problem is not None or bool((receive < 0).any()):
        raise ValueError(problem or "migrate: an input error on another rank")
    return _exchange(
        comm, arrays, order, send.tolist(), receive.tolist(), neighbour=False
    )
