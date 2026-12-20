"""Tests for the process grid in ``mpiarray.domain_decomposition``."""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import pytest
from maybempi import MPI

from mpiarray.domain_decomposition import (
    DomainDecomposition,
    PositionDecomposition,
)

size = MPI.COMM_WORLD.Get_size()


@pytest.mark.skipif(size != 6, reason="this test must run on exactly 6 MPI ranks")
def test_domain_decomposition_mpi6() -> None:
    """Six ranks on three decomposed axes: 2 * 1 * 3 processes."""
    ddcomp = DomainDecomposition(comm=MPI.COMM_WORLD, decompose=[True, True, True])
    assert ddcomp.proc_sizes == [2, 1, 3]


@pytest.mark.skipif(size != 6, reason="this test must run on exactly 6 MPI ranks")
@pytest.mark.parametrize("periodic", [True, False])
def test_domain_decomposition_neighbours_1d(periodic: bool) -> None:
    """One-dimensional neighbours wrap on a periodic axis and are null at walls."""
    comm = MPI.COMM_WORLD
    ddcomp = DomainDecomposition(comm=comm, decompose=[True], periodic=[periodic])
    rank = ddcomp.mpi_rank
    left, right = ddcomp.neighbour_ranks[0]

    if periodic:
        assert left == (rank - 1) % size
        assert right == (rank + 1) % size
    else:
        assert left == (MPI.PROC_NULL if rank == 0 else rank - 1)
        assert right == (MPI.PROC_NULL if rank == size - 1 else rank + 1)


@pytest.mark.parametrize("periodic", [(True, False), (False, False)])
def test_undecomposed_layout_is_replicated_on_every_rank(
    periodic: tuple[bool, bool],
) -> None:
    """Without decomposed axes every rank sits at process coordinate 0."""
    comm = MPI.COMM_WORLD
    ddcomp = DomainDecomposition(comm=comm, decompose=[False, False], periodic=periodic)

    assert ddcomp.replicated == (size > 1)
    assert ddcomp.proc_sizes == [1, 1]
    assert list(ddcomp.proc_coord) == [0, 0]
    assert all(list(ddcomp.get_proc_coord(rank)) == [0, 0] for rank in range(size))
    assert ddcomp.get_index_bounds((5, 3)) == [(0, 5), (0, 3)]
    rank = comm.Get_rank()
    for is_periodic, neighbours in zip(periodic, ddcomp.neighbour_ranks, strict=True):
        if is_periodic:
            assert neighbours == (rank, rank)
        else:
            assert neighbours == (MPI.PROC_NULL, MPI.PROC_NULL)


def test_layout_without_communicator() -> None:
    """``comm=None`` is a single-rank layout with periodic self-neighbours."""
    ddcomp = DomainDecomposition(
        comm=None, decompose=[True, False], periodic=(True, False)
    )
    assert ddcomp.get_index_bounds((7, 5)) == [(0, 7), (0, 5)]
    assert ddcomp.neighbour_ranks == [(0, 0), (MPI.PROC_NULL, MPI.PROC_NULL)]


@pytest.mark.parametrize("decompose", [[True, True], [True, False], [False, False]])
@pytest.mark.parametrize("periodic", [(True, False), (False, True)])
def test_layout_agrees_with_the_process_grid(
    decompose: list[bool],
    periodic: tuple[bool, bool],
) -> None:
    """The array layout puts the blocks and neighbours where the process grid does."""
    ddcomp = DomainDecomposition(
        comm=MPI.COMM_WORLD, decompose=decompose, periodic=periodic
    )
    layout = ddcomp.layout((12, 8, 3), halo=(1, 1, 0))

    assert list(layout.process_grid[:2]) == ddcomp.proc_sizes
    assert layout.process_grid[2] == 1
    assert list(layout.index_bounds[:2]) == ddcomp.get_index_bounds((12, 8))
    assert layout.index_bounds[2] == (0, 3)
    assert list(layout.neighbours[:2]) == ddcomp.neighbour_ranks
    assert layout.periodic == (*periodic, False)
    assert tuple(layout.process_coord[:2]) == tuple(ddcomp.proc_coord)


def test_layout_has_a_whole_component_axis() -> None:
    """Axes beyond the decomposition's are not split and need ``ndim`` extents."""
    ddcomp = DomainDecomposition(comm=None, decompose=[True, True])
    assert ddcomp.layout((6, 4, 2)).local_shape == (6, 4, 2)
    with pytest.raises(ValueError):
        ddcomp.layout((6,))


@pytest.mark.parametrize("periodic", [False, True])
def test_subdomain_edges_sit_on_the_node_cuts(periodic: bool) -> None:
    """Markers and fields share one split: the edges are the cut nodes' positions."""
    ddcomp = DomainDecomposition(comm=None, ndim=1, periodic=[periodic])
    ddcomp._proc_sizes = [3]
    num_nodes = 10
    cuts = ddcomp.node_cuts((num_nodes,))[0]
    assert cuts == (0, 4, 7, 10)
    spacing = 2.0 / (num_nodes if periodic else num_nodes - 1)
    edges = ddcomp.subdomain_edges(0, 1.0, 3.0, num_nodes)
    assert edges[0] == 1.0 and edges[-1] == 3.0
    assert edges[1:-1] == pytest.approx([1.0 + 4 * spacing, 1.0 + 7 * spacing])
    assert [ddcomp.get_index_bounds((num_nodes,), rank)[0] for rank in range(3)] == [
        (0, 4),
        (4, 7),
        (7, 10),
    ]


# --- Owner lookup ----------------------------------------------------------


def _decomposition(
    proc_sizes: list[int], periodic: bool, rank: int = 0
) -> DomainDecomposition:
    """Return a decomposition with a chosen process grid, as seen from ``rank``."""
    ndim = len(proc_sizes)
    ddcomp = DomainDecomposition(comm=None, ndim=ndim, periodic=[periodic] * ndim)
    ddcomp._proc_sizes = list(proc_sizes)
    ddcomp._mpi_size = math.prod(proc_sizes)
    ddcomp._mpi_rank = rank
    return ddcomp


def _reference_owners(
    ddcomp: DomainDecomposition, positions: np.ndarray, lower, upper, nodes
) -> np.ndarray:
    """Brute force: test every rank's box, the outermost boxes reaching to infinity."""
    owners = np.full(positions.shape[1], -1)
    for rank in range(math.prod(ddcomp.proc_sizes)):
        coord = ddcomp.get_proc_coord(rank)
        lo, hi = ddcomp.subdomain_bounds(rank, lower, upper, nodes)
        inside = np.ones(positions.shape[1], dtype=bool)
        for dim, num_procs in enumerate(ddcomp.proc_sizes):
            if coord[dim] > 0:
                inside &= positions[dim] >= lo[dim]
            if coord[dim] < num_procs - 1:
                inside &= positions[dim] < hi[dim]
        assert not np.any(owners[inside] >= 0), "boxes overlap"
        owners[inside] = rank
    return owners


CASES = [
    ([4], (1.0,), (3.0,), (10,)),
    ([3], (-1.0,), (2.0,), (11,)),
    ([2, 3], (0.0, 0.0), (1.0, 2.0), (9, 8)),
    ([3, 1, 2], (0.0, -1.0, 0.0), (1.0, 1.0, 3.0), (10, 5, 7)),
    ([2, 2, 2], (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (5, 6, 7)),
    ([1, 1], (0.0, 0.0), (1.0, 1.0), (5, 5)),
]


def _sample_positions(ddcomp, lower, upper, nodes) -> np.ndarray:
    """Random positions beyond the box plus every edge combination and its neighbours."""
    rng = np.random.default_rng(3)
    ndim = len(lower)
    width = np.array(upper) - np.array(lower)
    random = rng.uniform(
        np.array(lower)[:, None] - 0.3 * width[:, None],
        np.array(upper)[:, None] + 0.3 * width[:, None],
        (ndim, 300),
    )
    per_axis = []
    for dim in range(ndim):
        edges = ddcomp.subdomain_edges(dim, lower[dim], upper[dim], nodes[dim])
        values = []
        for edge in edges:
            values += [edge, np.nextafter(edge, -np.inf), np.nextafter(edge, np.inf)]
        values += [lower[dim] - 1.0, upper[dim] + 1.0]
        per_axis.append(values)
    grid = np.stack(
        np.meshgrid(*[np.array(v) for v in per_axis], indexing="ij"), axis=0
    ).reshape(ndim, -1)
    if grid.shape[1] > 3000:
        grid = grid[:, rng.choice(grid.shape[1], 3000, replace=False)]
    return np.concatenate([random, grid], axis=1)


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize(("proc_sizes", "lower", "upper", "nodes"), CASES)
def test_owner_ranks_match_the_brute_force_reference(
    proc_sizes, lower, upper, nodes, periodic
) -> None:
    """Vectorised owners, the owned mask and the scalar lookup agree with a reference."""
    ddcomp = _decomposition(proc_sizes, periodic)
    positions = _sample_positions(ddcomp, lower, upper, nodes)
    expected = _reference_owners(ddcomp, positions, lower, upper, nodes)

    owners = ddcomp.owner_ranks(positions, lower, upper, nodes)
    assert owners.dtype == np.int64
    assert owners.tolist() == expected.tolist()

    # The (n, ndim) layout gives the same answer.
    particle_major = ddcomp.owner_ranks(
        positions.T.copy(), lower, upper, nodes, layout="particle_major"
    )
    assert particle_major.tolist() == expected.tolist()

    # The scalar rule is the vector rule.
    for point, owner in list(zip(positions.T, expected, strict=True))[::7]:
        assert ddcomp.owner_rank_for_position(point, lower, upper, nodes) == owner

    # Each rank's mask is exactly "owner == me".
    for rank in range(math.prod(proc_sizes)):
        mine = _decomposition(proc_sizes, periodic, rank=rank)
        mask = mine.owned_mask(positions, lower, upper, nodes)
        assert mask.tolist() == (expected == rank).tolist()
        assert mask.tolist() == (owners == rank).tolist()


def test_out_of_range_positions_go_to_the_nearest_block() -> None:
    """Below the lower bound is the first block, at or above the upper bound the last."""
    ddcomp = _decomposition([2, 2], periodic=False)
    args = ((0.0, 0.0), (1.0, 1.0), (5, 5))
    points = np.array([[-5.0, 1.0, 5.0, -5.0], [-5.0, 1.0, 0.2, 0.9]])
    # Row-major ranks over (2, 2): (0,0)=0 (0,1)=1 (1,0)=2 (1,1)=3.
    assert ddcomp.owner_ranks(points, *args).tolist() == [0, 3, 2, 1]
    assert ddcomp.owner_rank_for_position((-1.0, -1.0), *args) == 0
    assert ddcomp.owner_rank_for_position((1.0, 1.0), *args) == 3
    assert ddcomp.owner_rank_for_position((2.0, 0.1), *args) == 2
    nan = np.array([[np.nan], [np.nan]])
    assert ddcomp.owner_ranks(nan, *args).tolist() == [3]
    assert _decomposition([2, 2], False, rank=3).owned_mask(nan, *args).tolist() == [
        True
    ]


def test_layout_is_explicit_when_n_equals_ndim() -> None:
    """A (2, 2) array is read by the layout argument, never guessed."""
    ddcomp = _decomposition([2, 1], periodic=False)
    args = ((0.0, 0.0), (1.0, 1.0), (5, 5))
    # component-major: points (0.1, 0.2) and (0.9, 0.8)
    positions = np.array([[0.1, 0.9], [0.2, 0.8]])
    assert ddcomp.owner_ranks(positions, *args).tolist() == [0, 1]
    # the same array as particle-major: points (0.1, 0.9) and (0.2, 0.8)
    assert ddcomp.owner_ranks(positions, *args, layout="particle_major").tolist() == [
        0,
        0,
    ]


def test_owner_ranks_validate_their_input() -> None:
    """Wrong shapes and layouts raise instead of being reinterpreted."""
    ddcomp = _decomposition([2, 1], periodic=False)
    args = ((0.0, 0.0), (1.0, 1.0), (5, 5))
    with pytest.raises(ValueError, match="components"):
        ddcomp.owner_ranks(np.zeros((3, 4)), *args)
    with pytest.raises(ValueError, match="components"):
        ddcomp.owner_ranks(np.zeros((4, 3)), *args, layout="particle_major")
    with pytest.raises(ValueError, match="2D"):
        ddcomp.owner_ranks(np.zeros(2), *args)
    with pytest.raises(ValueError, match="layout"):
        ddcomp.owner_ranks(np.zeros((2, 2)), *args, layout="rows")  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="Bounds"):
        ddcomp.owner_ranks(np.zeros((2, 2)), (0.0,), (1.0,), (5,))


def test_replicated_decomposition_owns_everything_on_rank_zero() -> None:
    """Without a decomposed axis every position is owned by every rank, listed as rank 0."""
    ddcomp = DomainDecomposition(comm=None, ndim=2)
    ddcomp._proc_sizes = [1, 1]
    ddcomp._replicated = True
    ddcomp._mpi_rank = 2
    ddcomp._mpi_size = 4
    args = ((0.0, 0.0), (1.0, 1.0), (5, 5))
    points = np.array([[-1.0, 0.5, 2.0], [0.3, 0.3, 0.3]])
    assert ddcomp.owner_ranks(points, *args).tolist() == [0, 0, 0]
    assert ddcomp.owned_mask(points, *args).tolist() == [True, True, True]


def test_position_decomposition_binds_the_grid() -> None:
    """The bound object satisfies the protocol and agrees with the methods."""
    ddcomp = _decomposition([2, 2], periodic=False, rank=1)
    args = ((0.0, 0.0), (1.0, 1.0), (5, 5))
    bound = ddcomp.position_decomposition(*args)
    assert isinstance(bound, PositionDecomposition)
    assert (bound.comm, bound.rank, bound.size) == (None, 1, 4)
    points = np.random.default_rng(0).uniform(-0.2, 1.2, (2, 50))
    assert bound.owners(points).tolist() == ddcomp.owner_ranks(points, *args).tolist()
    assert (
        bound.owned_mask(points).tolist() == ddcomp.owned_mask(points, *args).tolist()
    )
    with pytest.raises(ValueError, match="Bounds"):
        ddcomp.position_decomposition((0.0,), (1.0,), (5,))


def test_the_same_grid_gives_the_same_position_decomposition() -> None:
    """Species on one grid share the bound object; another grid gets its own."""
    ddcomp = _decomposition([2, 2], periodic=False, rank=1)
    bound = ddcomp.position_decomposition((0.0, 0.0), (1.0, 1.0), (5, 5))
    assert ddcomp.position_decomposition([0, 0], [1, 1], [5, 5]) is bound
    assert ddcomp.position_decomposition((0.0, 0.0), (1.0, 2.0), (5, 5)) is not bound


def test_owner_ranks_on_cupy() -> None:
    """With CuPy installed the lookup runs on the device and agrees with NumPy."""
    cp = pytest.importorskip("cupy")
    ddcomp = _decomposition([2, 3], periodic=False, rank=4)
    args = ((0.0, 0.0), (1.0, 2.0), (9, 8))
    points = np.random.default_rng(1).uniform(-0.3, 2.3, (2, 200))
    owners = ddcomp.owner_ranks(cp.asarray(points), *args)
    assert isinstance(owners, cp.ndarray)
    assert owners.get().tolist() == ddcomp.owner_ranks(points, *args).tolist()
    mask = ddcomp.owned_mask(cp.asarray(points), *args)
    assert mask.get().tolist() == ddcomp.owned_mask(points, *args).tolist()


@pytest.mark.skipif(size != 4, reason="this test must run on exactly 4 MPI ranks")
@pytest.mark.parametrize("periodic", [False, True])
def test_owner_ranks_mpi4(periodic: bool) -> None:
    """On 4 real ranks every position has one owner, which agrees with the mask."""
    comm = MPI.COMM_WORLD
    ddcomp = DomainDecomposition(
        comm=comm, decompose=[True, True], periodic=(periodic, periodic)
    )
    assert ddcomp.proc_sizes == [2, 2]
    args = ((0.0, 0.0), (1.0, 2.0), (9, 8))
    points = np.random.default_rng(8).uniform(-0.3, 2.3, (2, 400))
    bound = ddcomp.position_decomposition(*args)
    assert bound.rank == comm.Get_rank() and bound.size == 4 and bound.comm is comm

    owners = bound.owners(points)
    mine = bound.owned_mask(points)
    assert mine.tolist() == (owners == comm.Get_rank()).tolist()
    # Every rank, by the same data, sees every position owned by exactly one rank.
    counts = np.zeros(points.shape[1], dtype=np.int64)
    comm.Allreduce(mine.astype(np.int64), counts, op=MPI.SUM)
    assert np.all(counts == 1)
    # The owner lies inside the rank's own subdomain bounds for in-box positions.
    lo, hi = ddcomp.subdomain_bounds(comm.Get_rank(), *args)
    inside = np.all(
        (points >= np.array(lo)[:, None]) & (points < np.array(hi)[:, None]), axis=0
    )
    in_box = np.all((points >= 0) & (points < np.array([1.0, 2.0])[:, None]), axis=0)
    assert np.all(mine[inside & in_box])


# --- Preview without a communicator ----------------------------------------


class _FakeComm:
    """Just enough of a communicator for ``DomainDecomposition``: a size and a rank."""

    def __init__(self, size: int, rank: int) -> None:
        self._size, self._rank = size, rank

    def Get_size(self) -> int:
        return self._size

    def Get_rank(self) -> int:
        return self._rank


PREVIEW_CASES = [
    (1, [True, True, True]),
    (4, [True, True]),
    (6, [True, True, True]),
    (7, [True, True, True]),
    (8, [True, True, True]),
    (12, [True, True, False]),
    (12, [False, True, True]),
    (16, [True]),
    (4, [False, False]),
]


def test_preview_matches_the_mpi_test_expectations() -> None:
    """The splits the 4- and 6-rank MPI tests expect, without the ranks."""
    assert DomainDecomposition.preview(6, decompose=[True] * 3).proc_sizes == [2, 1, 3]
    assert DomainDecomposition.preview(4, decompose=[True] * 2).proc_sizes == [2, 2]
    assert DomainDecomposition.preview(8, ndim=3).proc_sizes == [2, 2, 2]


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize(("size", "decompose"), PREVIEW_CASES)
def test_preview_is_the_split_of_a_real_run(
    size: int, decompose: list[bool], periodic: bool
) -> None:
    """Seen from every rank, a preview equals the decomposition of a size-rank communicator."""
    shape = tuple(11 + 2 * axis for axis in range(len(decompose)))
    flags = [periodic] * len(decompose)
    for rank in range(size):
        real = DomainDecomposition(
            _FakeComm(size, rank), decompose=decompose, periodic=flags
        )
        preview = DomainDecomposition.preview(
            size, decompose=decompose, periodic=flags, rank=rank
        )
        assert preview.comm is None and preview.is_preview == (size > 1)
        assert (preview.mpi_size, preview.mpi_rank) == (size, rank)
        assert preview.proc_sizes == real.proc_sizes
        assert preview.replicated == real.replicated
        assert preview.proc_coord == real.proc_coord
        assert preview.neighbour_ranks == real.neighbour_ranks
        assert preview.node_cuts(shape) == real.node_cuts(shape)
        for other in range(size):
            assert preview.get_index_bounds(shape, other) == real.get_index_bounds(
                shape, other
            )


def test_preview_matches_mpi_compute_dims_for_balanced_sizes() -> None:
    """Where the balanced split is unique, it is also what MPI.Compute_dims picks."""
    try:
        from mpi4py import MPI
    except (ImportError, RuntimeError):  # RuntimeError: mpi4py without an MPI library
        pytest.skip("needs mpi4py with an MPI library")
    for size, ndim in [(4, 2), (8, 3), (9, 2), (27, 3), (16, 2)]:
        preview = DomainDecomposition.preview(size, ndim=ndim)
        assert preview.proc_sizes == list(MPI.Compute_dims(size, ndim))


def test_preview_with_processes_per_axis() -> None:
    """``proc_sizes`` fixes the process grid; the split axes are the decomposed ones."""
    preview = DomainDecomposition.preview(proc_sizes=[3, 1, 2], rank=5)
    assert preview.mpi_size == 6 and preview.proc_sizes == [3, 1, 2]
    assert preview.decompose == [True, False, True]
    assert preview.proc_coord == (2, 0, 1)
    assert preview.get_index_bounds((9, 4, 6)) == [(6, 9), (0, 4), (3, 6)]
    with pytest.raises(ValueError, match="multiply"):
        DomainDecomposition.preview(4, proc_sizes=[3, 1])
    with pytest.raises(ValueError, match="decompose"):
        DomainDecomposition.preview(proc_sizes=[2, 2], decompose=[True, False])
    with pytest.raises(ValueError, match="rank"):
        DomainDecomposition.preview(4, ndim=2, rank=4)
    with pytest.raises(ValueError, match="size or proc_sizes"):
        DomainDecomposition.preview(ndim=2)


def test_preview_has_no_layout() -> None:
    """A preview never communicates, so it refuses to build an array layout."""
    with pytest.raises(ValueError, match="preview"):
        DomainDecomposition.preview(4, ndim=2).layout((8, 8))
    # One process is an ordinary serial decomposition.
    assert DomainDecomposition.preview(1, ndim=2).layout((8, 8)).local_shape == (8, 8)


GRIDS = [
    (8, [True, True, True], (0.0, 0.0, 0.0), (2.0, 1.0, 1.0), (33, 17, 17)),
    (6, [True, True], (-1.0, 0.0), (1.0, 3.0), (10, 31)),
    (12, [True, True, False], (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (9, 13, 5)),
    (5, [True], (0.0,), (1.0,), (21,)),
]


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize(("size", "decompose", "lower", "upper", "nodes"), GRIDS)
def test_subdomain_boxes_tile_the_domain(
    size, decompose, lower, upper, nodes, periodic
) -> None:
    """The boxes cover the domain once: their volumes add up and no two overlap."""
    preview = DomainDecomposition.preview(
        size, decompose=decompose, periodic=[periodic] * len(decompose)
    )
    boxes = preview.subdomain_boxes(lower, upper, nodes)
    assert len(boxes) == size
    assert boxes[3 % size] == preview.subdomain_bounds(3 % size, lower, upper, nodes)
    lo = np.array([box[0] for box in boxes])
    hi = np.array([box[1] for box in boxes])
    assert np.all(hi > lo)
    assert np.all(lo >= np.array(lower)) and np.all(hi <= np.array(upper))
    assert np.prod(hi - lo, axis=1).sum() == pytest.approx(
        np.prod(np.array(upper) - np.array(lower))
    )
    for a in range(size):
        for b in range(a + 1, size):
            overlap = np.minimum(hi[a], hi[b]) - np.maximum(lo[a], lo[b])
            assert np.any(overlap <= 0), f"ranks {a} and {b} overlap"


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize(("size", "decompose", "lower", "upper", "nodes"), GRIDS)
def test_owned_bounds_agree_with_owned_mask(
    size, decompose, lower, upper, nodes, periodic
) -> None:
    """The per-axis bounds give exactly the mask for every point, including NaN."""
    rng = np.random.default_rng(4)
    points = rng.uniform(
        np.array(lower)[:, None] - 0.2,
        np.array(upper)[:, None] + 0.2,
        (len(lower), 300),
    )
    points[:, :4] = np.nan
    args = (lower, upper, nodes)
    for rank in range(size):
        preview = DomainDecomposition.preview(
            size, decompose=decompose, periodic=[periodic] * len(decompose), rank=rank
        )
        bound = preview.position_decomposition(*args)
        lo, hi, last = bound.owned_bounds()
        owned = np.ones(points.shape[1], dtype=bool)
        for dim in range(len(lower)):
            column = points[dim]
            owned &= ~(column < lo[dim])
            owned &= (last[dim] != 0) | (column < hi[dim])
        assert owned.tolist() == preview.owned_mask(points, *args).tolist()


@pytest.mark.parametrize(("size", "decompose", "lower", "upper", "nodes"), GRIDS)
def test_owner_ranks_agree_with_the_boxes(size, decompose, lower, upper, nodes) -> None:
    """A point inside a rank's box is owned by that rank, and by its mask only."""
    preview = DomainDecomposition.preview(size, decompose=decompose)
    boxes = preview.subdomain_boxes(lower, upper, nodes)
    rng = np.random.default_rng(5)
    points = rng.uniform(
        np.array(lower)[:, None], np.array(upper)[:, None], (len(lower), 500)
    )
    owners = preview.owner_ranks(points, lower, upper, nodes)
    for rank, (lo, hi) in enumerate(boxes):
        inside = np.all(
            (points >= np.array(lo)[:, None]) & (points < np.array(hi)[:, None]),
            axis=0,
        )
        assert np.all(owners[inside] == rank)
        centre = (np.array(lo) + np.array(hi)) / 2
        assert preview.owner_rank_for_position(centre, lower, upper, nodes) == rank
        mine = DomainDecomposition.preview(size, decompose=decompose, rank=rank)
        assert (
            mine.owned_mask(points, lower, upper, nodes).tolist()
            == (owners == rank).tolist()
        )


class _Outline:
    """A shape as the 2D view sees it: ``ndim`` and closed ``outlines()`` of shape (2, n)."""

    ndim = 2

    def outlines(self) -> list[np.ndarray]:
        angle = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
        return [np.array([1.0 + 0.3 * np.cos(angle), 0.5 + 0.3 * np.sin(angle)])]


def test_explicit_node_cuts_move_the_blocks_and_the_owners():
    preview = DomainDecomposition.preview(4, proc_sizes=[2, 2])
    shape = (11, 9)
    preview.set_node_cuts(shape, [(0, 3, 11), (0, 6, 9)])
    assert preview.node_cuts(shape) == ((0, 3, 11), (0, 6, 9))
    assert preview.get_index_bounds(shape, rank=3) == [(3, 11), (6, 9)]
    # another grid keeps the even split
    assert preview.node_cuts((21, 9)) == ((0, 11, 21), (0, 5, 9))
    # the subdomains and the owners follow the cuts: 10 cells over [0, 1] in x
    edges = preview.subdomain_edges(0, 0.0, 1.0, 11)
    assert edges == pytest.approx([0.0, 0.3, 1.0])
    owners = preview.owner_ranks(
        np.array([[0.25, 0.35, 0.35], [0.1, 0.1, 0.8]]), (0, 0), (1, 1), shape
    )
    assert owners.tolist() == [0, 2, 3]
    preview.set_node_cuts(shape, None)
    assert preview.node_cuts(shape) == ((0, 6, 11), (0, 5, 9))


@pytest.mark.parametrize(
    "cuts",
    [
        [(0, 3, 11), None],  # a split axis without cuts
        [(0, 3, 10), (0, 6, 9)],  # not to the end
        [(0, 3, 3, 11), (0, 6, 9)],  # three blocks for two ranks
        [(0, 11, 3), (0, 6, 9)],  # not increasing
    ],
)
def test_bad_node_cuts_are_refused(cuts):
    preview = DomainDecomposition.preview(4, proc_sizes=[2, 2])
    with pytest.raises(ValueError):
        preview.set_node_cuts((11, 9), cuts)


def test_balanced_node_cuts_share_the_weight():
    preview = DomainDecomposition.preview(4, proc_sizes=[4, 1])
    weights = np.zeros((20, 5))
    weights[:5] = 1.0  # the load in the first quarter
    cuts = preview.balanced_node_cuts((20, 5), weights)
    assert cuts[0] is not None and cuts[1] is None
    sums = [weights[a:b].sum() for a, b in itertools.pairwise(cuts[0])]
    assert max(sums) <= 2 * min(sums)
    assert cuts[0][-1] == 20
    # no weight: the even split; a minimum length per block
    assert preview.balanced_node_cuts((20, 5), np.zeros((20, 5)))[0] == (
        0,
        5,
        10,
        15,
        20,
    )
    found = preview.balanced_node_cuts(
        (20, 5), [np.r_[np.ones(2), np.zeros(18)], None], minimum=3
    )
    assert found[0] is not None
    assert all(b - a >= 3 for a, b in itertools.pairwise(found[0]))
    with pytest.raises(ValueError):
        preview.balanced_node_cuts((20, 5), np.ones((3, 3)))


@pytest.mark.skipif(size != 4, reason="this test must run on exactly 4 MPI ranks")
def test_explicit_cuts_lay_out_the_arrays_mpi4() -> None:
    """On 4 real ranks the layout, index bounds and owners follow the cuts set."""
    comm = MPI.COMM_WORLD
    ddcomp = DomainDecomposition(comm=comm, decompose=[True, True])
    shape = (9, 8)
    ddcomp.set_node_cuts(shape, [(0, 2, 9), (0, 5, 8)])
    layout = ddcomp.layout((*shape, 2), halo=1)
    assert [tuple(b) for b in layout.index_bounds[:2]] == ddcomp.get_index_bounds(shape)
    assert tuple(layout.index_bounds[2]) == (0, 2)
    # a position owned by this rank lies in its block
    args = ((0.0, 0.0), (1.0, 1.0), shape)
    lo, hi = ddcomp.subdomain_bounds(comm.Get_rank(), *args)
    centre = np.array([[(lo[0] + hi[0]) / 2], [(lo[1] + hi[1]) / 2]])
    assert ddcomp.owner_ranks(centre, *args).tolist() == [comm.Get_rank()]


@pytest.mark.skipif(size != 4, reason="this test must run on exactly 4 MPI ranks")
def test_a_grid_follows_its_cuts_mpi4() -> None:
    from mpiarray.grid import Grid

    grid = Grid(
        ndim=2,
        lower_bound=(0.0, 0.0),
        upper_bound=(1.0, 1.0),
        num_gridpoints=(9, 8),
        comm=MPI.COMM_WORLD,
        domain_decomposition=(True, True),
    )
    grid.set_node_cuts([(0, 2, 9), (0, 5, 8)])
    bounds = grid.domain_decomposition_class.get_index_bounds((9, 8))
    assert grid.proc_index_bounds == [tuple(b) for b in bounds]
    assert grid.num_gridpoints_local == tuple(b - a for a, b in bounds)
    grid.set_node_cuts(None)
    assert grid.proc_index_bounds == [
        tuple(b) for b in grid.domain_decomposition_class.get_index_bounds((9, 8))
    ]


@pytest.mark.parametrize(
    ("size", "decompose", "expected"),
    [
        (6, [True, True, True], [2, 1, 3]),
        (16, [True, True, True], [2, 2, 4]),
        (7, [True, True], [1, 7]),
        (4, [False, True, False], [1, 4, 1]),
        (4, [False, False], [1, 1]),
    ],
)
def test_calculate_proc_sizes(
    size: int, decompose: list[bool], expected: list[int]
) -> None:
    from mpiarray.domain_decomposition import calculate_proc_sizes

    assert calculate_proc_sizes(size, decompose) == expected


@pytest.mark.parametrize(
    ("proc_sizes", "periodic"),
    [
        ((4,), (True,)),
        ((4,), (False,)),
        ((2,), (True,)),
        ((3, 2), (False, True)),
        ((3, 3, 2), (True, False, True)),
        ((1, 4), (True, True)),
    ],
)
def test_adjacent_ranks_are_the_blocks_one_step_away(
    proc_sizes: tuple[int, ...], periodic: tuple[bool, ...]
) -> None:
    """Every block reached by a move of less than a block width, and no other."""
    size = math.prod(proc_sizes)
    ndim = len(proc_sizes)
    grid = ((0.0,) * ndim, (1.0,) * ndim, (13,) * ndim)
    for rank in range(size):
        ddcomp = DomainDecomposition.preview(
            proc_sizes=proc_sizes, periodic=periodic, rank=rank
        )
        low, high = ddcomp.subdomain_bounds(rank, *grid)
        # points around the block, a little beyond each face, edge and corner
        points = []
        for offset in itertools.product((-1, 0, 1), repeat=ndim):
            point = []
            for axis, step in enumerate(offset):
                width = high[axis] - low[axis]
                x = low[axis] + 0.5 * width + step * 0.6 * width
                if periodic[axis]:
                    x %= 1.0
                point.append(x)
            points.append(point)
        owners = ddcomp.owner_ranks(np.array(points).T, *grid)
        expected = tuple(sorted(set(int(o) for o in owners) - {rank}))
        assert ddcomp.adjacent_ranks == expected
        bound: Any = ddcomp.position_decomposition(*grid)
        assert bound.neighbours == expected


def test_replicated_decomposition_has_no_adjacent_ranks() -> None:
    ddcomp = DomainDecomposition.preview(4, decompose=[False, False])
    assert ddcomp.adjacent_ranks == ()
