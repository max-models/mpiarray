"""Tests of BoundingBox and Grid."""

import cunumpy as xp
import pytest
from maybempi import MPI

from mpiarray.boundingbox import BoundingBox
from mpiarray.grid import Grid


def test_domain(verbose: bool = False) -> None:
    # Test domain
    """Verify basic domain construction."""
    domain = BoundingBox(lower_bound=(0, 0), upper_bound=(1, 1))
    xmin = 0.5
    ymid = 0.5
    expected_positions = {
        (xmin - 1, ymid - 1): [-1, -1],
        (xmin - 1, ymid): [-1, 0],
        (xmin - 1, ymid + 1): [-1, 1],
        (xmin, ymid - 1): [0, -1],
        (xmin, ymid): [0, 0],
        (xmin, ymid + 1): [0, 1],
        (xmin + 1, ymid - 1): [1, -1],
        (xmin + 1, ymid): [1, 0],
        (xmin + 1, ymid + 1): [1, 1],
    }

    for (x, y), expected in expected_positions.items():
        result = domain.get_relative_position(coords=[x, y])
        assert xp.array_equal(result, expected), f"Failed for position ({x}, {y})"

    domain = BoundingBox(lower_bound=(0, 0), upper_bound=(1, 1))
    xmin = 0.5
    ymid = 0.5
    for dx in [-1, 0, 1]:
        for dy in [-1, 0, 1]:
            assert domain.get_relative_position([xmin + dx, ymid + dy]) == [dx, dy]


def test_grid(verbose: bool = False) -> None:
    """Verify grid construction."""
    grid = Grid(ndim=2, lower_bound=(0, 0), upper_bound=(1, 1), num_gridpoints=(10, 10))
    assert grid.ndim == 2
    assert xp.allclose(grid.lower_bound, (0, 0))
    assert xp.allclose(grid.upper_bound, (1, 1))
    assert xp.allclose(grid.num_gridpoints, (10, 10))

    print(grid)


def test_1d_grid_accepts_scalar_arguments() -> None:
    """1D grid construction accepts scalar-style arguments."""
    domain = BoundingBox(lower_bound=0.0, upper_bound=1.0)
    grid = Grid(ndim=1, lower_bound=0.0, upper_bound=1.0, num_gridpoints=10)

    assert domain.lower_bound == (0.0,)
    assert domain.upper_bound == (1.0,)
    assert grid.num_gridpoints == (10,)


def test_3d_grid_indices_cover_z_extent() -> None:
    """3D index generation must iterate over the z-axis grid size."""
    grid = Grid(
        ndim=3,
        lower_bound=(0.0, 0.0, 0.0),
        upper_bound=(1.0, 1.0, 1.0),
        num_gridpoints=(2, 3, 4),
    )

    indices = grid.indices
    assert len(indices) == 2 * 3 * 4
    assert (1, 2, 3) in indices
    assert max(k for _, _, k in indices) == 3


if __name__ == "__main__":
    pytest.main()


SIZE = MPI.COMM_WORLD.Get_size()


@pytest.mark.skipif(SIZE != 4, reason="this test must run on exactly 4 MPI ranks")
def test_grid_uses_process_coordinates_for_multidimensional_splits() -> None:
    """Each rank should index per-axis splits with its process coordinates."""
    comm = MPI.COMM_WORLD
    grid = Grid(
        ndim=2,
        lower_bound=(0.0, 0.0),
        upper_bound=(0.06, 0.02),
        num_gridpoints=(18, 12),
        comm=comm,
        domain_decomposition=(True, True),
    )

    assert grid.num_gridpoints_local == (9, 6)
    assert grid.proc_index_bounds == grid.domain_decomposition_class.get_index_bounds(
        grid.num_gridpoints,
    )


@pytest.mark.parametrize("periodic", [(True, False), (False, True), (False, False)])
@pytest.mark.parametrize("decompose", [(True, True), (False, False)])
def test_grid_neighbours_respect_periodicity_and_replication(
    periodic: tuple[bool, bool],
    decompose: tuple[bool, bool],
) -> None:
    """Grid neighbours wrap on periodic axes and match the decomposition's."""
    comm = MPI.COMM_WORLD
    grid = Grid(
        ndim=2,
        lower_bound=(0.0, 0.0),
        upper_bound=(1.0, 1.0),
        num_gridpoints=(12, 8),
        comm=comm,
        domain_decomposition=decompose,
        periodic=periodic,
    )
    decomposition = grid.domain_decomposition_class

    assert grid.neighbor_ranks == list(decomposition.neighbour_ranks)
    for axis, (left, right) in enumerate(grid.neighbor_ranks):
        if periodic[axis]:
            assert MPI.PROC_NULL not in (left, right)
        elif decomposition.proc_sizes[axis] == 1:
            assert (left, right) == (MPI.PROC_NULL, MPI.PROC_NULL)
    for left, right in grid.neighbor_ranks:
        assert all(r == MPI.PROC_NULL or 0 <= r < SIZE for r in (left, right))
