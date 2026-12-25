"""Move elements between flat arrays on the ranks of a communicator, by index.

An `IndexPlan` is a list of rows, one per element: the rank, the array and the
flat index it is read from, and the rank, the array and the flat index it is
written to. The arrays are plain arrays of one rank (NumPy, or CuPy with
cunumpy's GPU backend), given to `IndexPlan.execute` and read through their
flat C-order view; a plan is a fixed pattern of indices, so one plan serves
every set of arrays of the same sizes (several fields of one mesh).

```python
plan = mpa.IndexPlan(
    source_rank, source_array, source_index,  # one entry per element
    target_rank, target_array, target_index,
)
plan.execute([data], [data])  # every step: gather, one Alltoallv, scatter
```

This is the transport of schedules computed as index arrays (the halos and
restriction of an adaptive mesh, with every patch's cells at an offset in one
flat array per rank); `CopyPlan` copies boxes between `DistributedArray`
objects instead.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import cunumpy as xp
import numpy as np
import scope_profiler as sp

from mpiarray._mpi import MPI, check_collective, default_comm
from mpiarray._profiling import PROFILE_TAGS
from mpiarray.points import _create_neighbour_graph, _neighbour_graph

_MODES = ("set", "add")

#: Peers up to which a graph is used even when every rank talks to every other.
_FEW_PEERS = 8


def _rows(name: str, value: Any, size: int | None) -> np.ndarray:
    """One column of the rows as a flat int64 NumPy array of ``size`` entries."""
    column = np.asarray(xp.to_numpy(value)).astype(np.int64, copy=False).reshape(-1)
    if size is not None and column.size != size:
        raise ValueError(f"{name} has {column.size} entries, expected {size}")
    return column


def _grouped(array: np.ndarray, *columns: np.ndarray) -> list[tuple]:
    """``(array number, *columns of its rows)`` per array, as device arrays."""
    groups = []
    if array.size == 0:
        return groups
    order = np.argsort(array, kind="stable")
    numbers, starts = np.unique(array[order], return_index=True)
    ends = np.append(starts[1:], order.size)
    for number, start, end in zip(numbers.tolist(), starts, ends, strict=True):
        chosen = order[start:end]
        groups.append(
            (
                number,
                *(xp.asarray(column[chosen].astype(np.intp)) for column in columns),
            )
        )
    return groups


class _Side:
    """The rows of one rank on one side (sending or receiving), grouped by array.

    The buffer holds the elements for (or from) rank 0, then rank 1, ...; in
    the order of the rows for each rank. ``groups`` is a list of
    ``(array number, flat indices, buffer places)``.
    """

    def __init__(
        self, other: np.ndarray, array: np.ndarray, index: np.ndarray, size: int
    ) -> None:
        order = np.argsort(other, kind="stable")
        self.counts = np.bincount(other, minlength=size).astype(np.int64)
        self.offsets = np.concatenate(([0], np.cumsum(self.counts)[:-1]))
        place = np.empty(other.size, dtype=np.int64)
        place[order] = np.arange(other.size, dtype=np.int64)
        self.groups = _grouped(array, index, place)


def _pairs(
    source_array: np.ndarray,
    target_array: np.ndarray,
    source_index: np.ndarray,
    target_index: np.ndarray,
) -> list[tuple]:
    """The copies within a rank: ``(source, target, source indices, target indices)`` per pair of arrays."""
    if source_array.size == 0:
        return []
    key = source_array * (int(target_array.max()) + 1) + target_array
    order = np.argsort(key, kind="stable")
    _, starts = np.unique(key[order], return_index=True)
    pairs = []
    for chosen in np.split(order, starts[1:]):
        pairs.append(
            (
                int(source_array[chosen[0]]),
                int(target_array[chosen[0]]),
                xp.asarray(source_index[chosen].astype(np.intp)),
                xp.asarray(target_index[chosen].astype(np.intp)),
            )
        )
    return pairs


def _flat(array: Any, kind: str, number: int) -> Any:
    """The flat C-order view of an array of `IndexPlan.execute`."""
    if not array.flags.c_contiguous:
        raise ValueError(f"{kind} array {number} is not C-contiguous")
    return array.reshape(-1)


def _peer_spec(
    counts: np.ndarray, peers: tuple[int, ...]
) -> tuple[list[int], list[int]]:
    """Counts and offsets of the rows for the ``peers``, in their sorted order."""
    values = [int(counts[q]) for q in peers]
    offsets: list[int] = []
    total = 0
    for value in values:
        offsets.append(total)
        total += value
    return values, offsets


def _exchange(
    comm: Any,
    graph: Any,
    sendbuf: Any,
    recvbuf: Any,
    send_spec: tuple[list[int], list[int]] | tuple[np.ndarray, np.ndarray],
    receive_spec: tuple[list[int], list[int]] | tuple[np.ndarray, np.ndarray],
    *,
    neighbour: bool,
) -> None:
    """Exchange the packed buffers on the neighbour graph or over all ranks."""
    if neighbour:
        graph.Neighbor_alltoallv([sendbuf, send_spec], [recvbuf, receive_spec])
    else:
        comm.Alltoallv([sendbuf, send_spec], [recvbuf, receive_spec])


class IndexPlan:
    """Move elements between flat arrays on the ranks of ``comm``, by index, again and again.

    Every row is one element: it is read from the flat index ``source_index``
    of the array ``source_array`` on the rank ``source_rank`` and written to
    the flat index ``target_index`` of the array ``target_array`` on the rank
    ``target_rank``. The arrays are numbered per rank: ``source_array`` numbers
    the list of sources a rank passes to `execute`, ``target_array`` the list
    of targets. A row whose ranks are equal is a copy within the rank.

    Collective over ``comm`` (default: ``MPI.COMM_WORLD``). Every rank passes
    the rows it takes part in, or more (all rows, as when every rank computes
    the whole pattern): a rank keeps the rows it sends or receives. The rows
    between two ranks must be in the same order on both; with all rows on
    every rank they are. Nothing is sent to build the plan except one
    ``alltoall`` of the counts, which checks that the ranks agree, and one
    ``allgather`` of the error and the number of peers of every rank.

    When every rank's rows go to a few ranks (at most eight peers, or a strict
    subset of the other ranks when there are more), the plan exchanges on a
    graph communicator made of its peers, shared with `mpiarray.migrate` (one
    current graph per communicator, built collectively on the first execute and
    rebuilt when another plan or migration changes it): one ``Neighbor_alltoallv``.
    Otherwise it uses ``Alltoallv`` over all ranks. With ``neighbours``, rows
    going beyond them make every rank take the all-rank path. `uses_neighbours`
    says which path the plan takes.

    In ``mode="set"`` an element is written once (a target index appears in one
    row); in ``mode="add"`` the values of the rows with the same target are
    added to it (``add.at``; on CuPy not for 8 and 16 bit integers or booleans),
    as for sums into shared cells. Every source is
    read before any target is written, so a plan may write into the array it
    reads from.

    Args:
        source_rank: The rank of every row's source.
        source_array: The number of the source array, on its rank.
        source_index: The flat index in that array.
        target_rank: The rank of every row's target.
        target_array: The number of the target array, on its rank.
        target_index: The flat index in that array.
        mode: ``"set"`` or ``"add"``.
        comm: The communicator of the ranks.
        neighbours: The ranks rows usually go to (a sequence of ints), or
            ``None`` (the default): the active peers of the rows. With
            ``neighbours``, a row to a rank outside the list makes every rank
            take the all-rank path.

    Raises:
        ValueError: If the columns differ in length, a rank or a neighbour is
            outside ``comm``, an index or array number is negative, the mode is
            unknown, or (on every rank) two ranks disagree on the rows between
            them.
    """

    def __init__(
        self,
        source_rank: Any,
        source_array: Any,
        source_index: Any,
        target_rank: Any,
        target_array: Any,
        target_index: Any,
        *,
        mode: str = "set",
        comm: Any = None,
        neighbours: Any = None,
    ) -> None:
        """Keep this rank's rows; collective (counts ``alltoall``, peers ``allgather``)."""
        self.mode = mode
        self._comm = default_comm() if comm is None else comm
        size = self._size = self._comm.Get_size()
        rank = self._comm.Get_rank()
        peers: tuple[int, ...] = ()
        self._peers = peers
        self._use_neighbours = False
        self._send_neighbour: tuple[list[int], list[int]] = ([], [])
        self._receive_neighbour: tuple[list[int], list[int]] = ([], [])
        has_neighbours = neighbours is not None
        error: str | None = None
        source_rows: np.ndarray = np.zeros(0, dtype=np.int64)
        n = 0
        columns: dict[str, np.ndarray] = {}
        try:
            if mode not in _MODES:
                raise ValueError(f"mode must be one of {_MODES}, got {mode!r}")
            source_rows = _rows("source_rank", source_rank, None)
            n = source_rows.size
            columns = {
                "source_array": _rows("source_array", source_array, n),
                "source_index": _rows("source_index", source_index, n),
                "target_rank": _rows("target_rank", target_rank, n),
                "target_array": _rows("target_array", target_array, n),
                "target_index": _rows("target_index", target_index, n),
            }
        except (TypeError, ValueError) as exc:
            error = str(exc)
        allowed: set[int] | None = None
        message = f"neighbours must be ranks between 0 and {size - 1}"
        if error is None and has_neighbours:
            try:
                given = list(neighbours)
            except TypeError:
                error = message
            else:
                if any(
                    isinstance(r, (bool, np.bool_))
                    or not isinstance(r, (int, np.integer))
                    for r in given
                ):
                    error = message
                else:
                    allowed = {int(r) for r in given} - {rank}
                    if any(r < 0 or r >= size for r in allowed):
                        error = message
        if error is None:
            assert columns
            if n:
                target_column = columns["target_rank"]
                low = min(int(source_rows.min()), int(target_column.min()))
                high = max(int(source_rows.max()), int(target_column.max()))
                if low < 0 or high >= size:
                    error = f"a rank of the rows is outside the communicator of {size} ranks"
            if error is None and any(
                column.size and column.min() < 0
                for name, column in columns.items()
                if name != "target_rank"
            ):
                error = "the array numbers and indices must not be negative"
        target_rank = columns.get("target_rank", np.zeros(0, dtype=np.int64))
        with sp.region("mpiarray.IndexPlan.plan", tags=PROFILE_TAGS):
            if error is None:
                local = (source_rows == rank) & (target_rank == rank)
                sends = (source_rows == rank) & ~local
                receives = (target_rank == rank) & ~local
                self._local = _pairs(
                    columns["source_array"][local],
                    columns["target_array"][local],
                    columns["source_index"][local],
                    columns["target_index"][local],
                )
                self._send = _Side(
                    target_rank[sends],
                    columns["source_array"][sends],
                    columns["source_index"][sends],
                    size,
                )
                self._receive = _Side(
                    source_rows[receives],
                    columns["target_array"][receives],
                    columns["target_index"][receives],
                    size,
                )
                self._num_local = int(np.count_nonzero(local))
                counts = self._send.counts.tolist()
                peers = tuple(
                    int(q)
                    for q in np.flatnonzero(self._send.counts + self._receive.counts)
                )
                degree = len(peers)
                beyond = allowed is not None and any(q not in allowed for q in peers)
                self._need_sources = (
                    max(
                        (
                            [src for src, _, _, _ in self._local]
                            + [group[0] for group in self._send.groups]
                        ),
                        default=-1,
                    )
                    + 1
                )
                self._need_targets = (
                    max(
                        (
                            [dst for _, dst, _, _ in self._local]
                            + [group[0] for group in self._receive.groups]
                        ),
                        default=-1,
                    )
                    + 1
                )
            else:
                counts = [-1] * size
                degree = 0
                beyond = False
                self._need_sources = 0
                self._need_targets = 0
            disagree = "the ranks disagree on the rows between them"
            problem = error
            if size > 1:
                theirs = self._comm.alltoall(counts)
                if error is None and theirs != self._receive.counts.tolist():
                    problem = disagree
                gathered = self._comm.allgather(
                    (problem, degree, beyond, has_neighbours)
                )
            else:
                gathered = [(problem, degree, beyond, has_neighbours)]
            problems = [item[0] for item in gathered]
            degrees = [int(item[1]) for item in gathered]
            beyond_any = any(item[2] for item in gathered)
            given_neighbours = [bool(item[3]) for item in gathered]
            partial = any(given_neighbours) and not all(given_neighbours)
            if partial:
                partial_message = "neighbours must be given on every rank or on none"
                problems = [partial_message] * len(problems)
        # an error of a rank's own rows first: it makes the counts disagree elsewhere
        errors = sorted({p for p in problems if p}, key=lambda p: p == disagree)
        if errors:
            raise ValueError(errors[0])
        self._peers = peers
        self._send_neighbour = _peer_spec(self._send.counts, peers)
        self._receive_neighbour = _peer_spec(self._receive.counts, peers)
        most = max(degrees, default=0)
        few = 0 < most <= _FEW_PEERS or 0 < most < size - 1
        chosen = has_neighbours or few
        self._use_neighbours = bool(size > 1 and chosen and not beyond_any)

    @property
    def num_sent(self) -> int:
        """Elements this rank sends to other ranks per `execute`."""
        return int(self._send.counts.sum())

    @property
    def num_received(self) -> int:
        """Elements this rank receives from other ranks per `execute`."""
        return int(self._receive.counts.sum())

    @property
    def num_local(self) -> int:
        """Elements copied within this rank per `execute`."""
        return self._num_local

    @property
    def uses_neighbours(self) -> bool:
        """Whether the plan exchanges on the peer graph (else over all ranks)."""
        return self._use_neighbours

    def _write(self, target: Any, index: Any, values: Any) -> None:
        if self.mode == "set":
            target[index] = values
        elif target.dtype.kind == "c":
            # cupy.add.at takes no complex arrays: the two parts, as views
            xp.add.at(target.real, index, values.real)
            xp.add.at(target.imag, index, values.imag)
        else:
            xp.add.at(target, index, values)

    def _check_and_graph(self, problem: str | None) -> Any:
        """Raise together on an input error, and return the graph if needed.

        The graphs are shared with `mpiarray.migrate` (one per neighbour set on each
        communicator); a rank without the current graph, or with a graph from another
        creation, makes every rank build theirs again, so no rank waits on two
        different creations. One ``Allreduce`` checks the input error on every rank
        and the graph state and generation in the same call, also on the all-rank
        path.
        """
        cached = (
            _neighbour_graph(self._comm, self._peers) if self._use_neighbours else None
        )
        graph, generation = cached if cached is not None else (None, 0)
        flag = np.array(
            [
                1 if self._use_neighbours and graph is None else 0,
                1 if problem is not None else 0,
                generation,
                generation * generation,
            ],
            np.int64,
        )
        self._comm.Allreduce(MPI.IN_PLACE, flag, op=MPI.SUM)
        if flag[1]:
            raise ValueError(problem or "index plan: an input error on another rank")
        size = self._comm.Get_size()
        same_generation = flag[0] == 0 and size * int(flag[3]) == int(flag[2]) * int(
            flag[2]
        )
        if self._use_neighbours and not same_generation:
            graph, generation = _create_neighbour_graph(self._comm, self._peers)
        return graph

    @sp.profile("mpiarray.IndexPlan.execute", tags=PROFILE_TAGS)
    def execute(self, sources: Sequence[Any], targets: Sequence[Any]) -> None:
        """Move the elements from ``sources`` into ``targets``.

        Collective over the plan's communicator when it has more than one rank.
        An input error on one rank raises on every rank instead of leaving the
        others waiting.

        Args:
            sources: This rank's source arrays, numbered as in the rows.
            targets: This rank's target arrays (may be the same arrays).

        Raises:
            ValueError: If an array is not C-contiguous, or not enough arrays
                are passed for the plan's array numbers.
        """
        flat_sources: list[Any] = []
        flat_targets: list[Any] = []
        problem: str | None = None
        try:
            flat_sources = [_flat(a, "source", k) for k, a in enumerate(sources)]
            if len(flat_sources) < self._need_sources:
                problem = (
                    f"the plan needs {self._need_sources} source arrays, "
                    f"got {len(flat_sources)}"
                )
            else:
                flat_targets = [_flat(a, "target", k) for k, a in enumerate(targets)]
                if len(flat_targets) < self._need_targets:
                    problem = (
                        f"the plan needs {self._need_targets} target arrays, "
                        f"got {len(flat_targets)}"
                    )
        except ValueError as exc:
            problem = str(exc)
        graph = None
        if self._size > 1:
            check_collective(self._comm, "index plan")
            graph = self._check_and_graph(problem)
        elif problem is not None:
            raise ValueError(problem)
        # read every source before writing any target
        local = [
            (target, target_index, flat_sources[source][source_index])
            for source, target, source_index, target_index in self._local
        ]
        receive = None
        if self._size > 1:
            dtype = (flat_sources or flat_targets)[0].dtype
            send = xp.empty(self.num_sent, dtype=dtype)
            for number, index, place in self._send.groups:
                send[place] = flat_sources[number][index]
            receive = xp.empty(self.num_received, dtype=dtype)
            send_spec = (
                self._send_neighbour
                if self._use_neighbours
                else (self._send.counts, self._send.offsets)
            )
            receive_spec = (
                self._receive_neighbour
                if self._use_neighbours
                else (self._receive.counts, self._receive.offsets)
            )
            receiving = xp.mpi.mpi_buffer(receive, send=False, recv=True)
            with xp.mpi.mpi_buffer(send) as sendbuf, receiving as recvbuf:
                _exchange(
                    self._comm,
                    graph,
                    sendbuf,
                    recvbuf,
                    send_spec,
                    receive_spec,
                    neighbour=self._use_neighbours,
                )
        for target, index, values in local:
            self._write(flat_targets[target], index, values)
        if receive is not None:
            for number, index, place in self._receive.groups:
                self._write(flat_targets[number], index, receive[place])

    def __repr__(self) -> str:
        """The mode and the element counts of this rank."""
        return (
            f"IndexPlan(mode={self.mode!r}, local={self.num_local}, "
            f"sent={self.num_sent}, received={self.num_received})"
        )
