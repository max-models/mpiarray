"""Tests of BoundingBox and Grid."""

from dataclasses import dataclass

import cunumpy as xp
import numpy as np
import pytest
from maybempi import MPI

from mpiarray.boundingbox import BoundingBox
from mpiarray.grid import Grid, GridParams, periodic_flags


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


def test_node_points_follow_the_indices() -> None:
    """Column n of node_points is node_coordinates of the n-th index, in 1D and 2D."""
    grid = Grid(
        ndim=2, lower_bound=(0.0, 1.0), upper_bound=(1.0, 3.0), num_gridpoints=(3, 5)
    )
    points = grid.node_points()
    assert points.shape == (2, 15)
    for n, index in enumerate(grid.indices):
        np.testing.assert_allclose(points[:, n], grid.node_coordinates(index))
    np.testing.assert_allclose(grid.node_coordinates((2, 4)), (1.0, 3.0))
    with pytest.raises(ValueError, match="2 entries"):
        grid.node_coordinates(1)
    line = Grid(ndim=1, lower_bound=0.0, upper_bound=2.0, num_gridpoints=5)
    np.testing.assert_allclose(line.node_coordinates(3), (1.5,))


def test_indices_from_mask_keep_the_order_of_indices() -> None:
    grid = Grid(ndim=2, lower_bound=(0, 0), upper_bound=(1, 1), num_gridpoints=(3, 2))
    mask = np.zeros((3, 2), dtype=bool)
    mask[0, 1] = mask[2, 0] = True
    assert grid.indices_from_mask(mask) == [(0, 1), (2, 0)]
    assert grid.indices_from_mask(mask.ravel()) == [(0, 1), (2, 0)]
    line = Grid(ndim=1, lower_bound=0, upper_bound=1, num_gridpoints=4)
    assert line.indices_from_mask(np.array([False, True, False, True])) == [1, 3]


def test_cell_indices_inside_and_outside() -> None:
    grid = Grid(ndim=2, lower_bound=(0, 0), upper_bound=(1, 1), num_gridpoints=(5, 3))
    assert grid.get_cell_indices(0.3, 0.6) == (1, 1)
    assert grid.get_cell_indices(1.5, 0.5) == ()
    with pytest.raises(ValueError, match="2 dimensions"):
        grid.get_cell_indices(0.5)


@pytest.mark.parametrize("periodic", [False, True])
def test_grid_points_and_meshgrid(periodic: bool) -> None:
    """A periodic axis stops one spacing before the upper bound."""
    grid = Grid(
        ndim=2,
        lower_bound=(0, 0),
        upper_bound=(1, 2),
        num_gridpoints=(4, 3),
        periodic=(periodic, False),
    )
    x, y = (xp.to_numpy(a) for a in grid.get_grid_points())
    expected_x = np.arange(4) / 4 if periodic else np.linspace(0, 1, 4)
    np.testing.assert_allclose(x, expected_x)
    np.testing.assert_allclose(y, [0, 1, 2])
    assert grid.periodic == (periodic, False)
    mesh_x, mesh_y = grid.meshgrid
    assert mesh_x.shape == mesh_y.shape == (3, 4)


def test_a_serial_grid_holds_every_node() -> None:
    grid = Grid(
        ndim=2,
        lower_bound=(0, 0),
        upper_bound=(1, 1),
        num_gridpoints=(6, 4),
        num_ghost_points=1,
    )
    assert grid.num_gridpoints_local == (6, 4)
    assert grid.num_gridpoints_local_with_ghosts == (8, 6)
    assert grid.proc_index_bounds == [(0, 6), (0, 4)]
    assert grid.mpi_rank == 0 and grid.mpi_size == 1 and grid.comm is None
    assert grid.proc_sizes == [1, 1]


def test_bounding_box_properties_and_checks() -> None:
    box = BoundingBox(lower_bound=[0.0, -1.0], upper_bound=iter((2.0, 1.0)))
    assert box.ndim == 2
    assert box.midpoint == (1.0, 0.0)
    assert box.sidelengths == (2.0, 2.0)
    np.testing.assert_allclose(xp.to_numpy(box.bounds.midpoint), (1.0, 0.0))
    assert box.contains((0.0, 0.0)) and not box.contains((2.0, 0.0))
    assert box.periodic == (False, False)
    with pytest.raises(ValueError, match="same length"):
        BoundingBox(lower_bound=(0, 0), upper_bound=(1,))
    with pytest.raises(ValueError, match="1, 2, or 3"):
        BoundingBox(lower_bound=(0,) * 4, upper_bound=(1,) * 4)
    with pytest.raises(ValueError, match="upper bound"):
        BoundingBox(lower_bound=(1,), upper_bound=(0,))
    with pytest.raises(TypeError):
        BoundingBox(lower_bound="0", upper_bound="1")
    with pytest.raises(ValueError, match="length 2"):
        BoundingBox(lower_bound=(0, 0), upper_bound=(1, 1), periodic=(True,))


def test_random_positions_lie_in_the_box() -> None:
    box = BoundingBox(lower_bound=(0.0, 10.0), upper_bound=(1.0, 12.0))
    one = xp.to_numpy(box.draw_random_position())
    assert box.contains(tuple(one))
    many = box.draw_random_positions(50)
    assert many is not None and many.shape == (2, 50)
    many = xp.to_numpy(many)
    assert (many[0] >= 0).all() and (many[0] < 1).all()
    assert (many[1] >= 10).all() and (many[1] < 12).all()
    out = xp.zeros((2, 7))
    assert box.draw_random_positions(7, out=out) is None
    assert (xp.to_numpy(out)[1] >= 10).all()


def test_a_device_scalar_bound_becomes_a_float() -> None:
    """A 0-d array with __cuda_array_interface__ (a CuPy scalar) is taken as a float."""

    class DeviceScalar(float):
        __cuda_array_interface__: dict = {}

    box = BoundingBox(lower_bound=(DeviceScalar(0.5),), upper_bound=(1.0,))
    assert type(box.lower_bound[0]) is float


@dataclass
class _Params:
    """A plain parameter group: what `Grid.from_params` reads, nothing of plasma-params."""

    ndim: int
    lower_bound: tuple[float, ...]
    upper_bound: tuple[float, ...]
    num_gridpoints: int | tuple[int, ...]
    domain_decomposition: list[bool] | None = None


class _Walls:
    periodic_axes = (False, True)


def test_from_params_builds_the_declared_grid() -> None:
    params = _Params(
        ndim=2, lower_bound=(0.0, -1.0), upper_bound=(1.0, 1.0), num_gridpoints=(11, 8)
    )
    assert isinstance(params, GridParams)
    grid = Grid.from_params(params, _Walls())
    assert grid.periodic == (False, True)
    assert grid.num_gridpoints == (11, 8)
    # anisotropic: L/(n-1) on the bounded axis, L/n on the periodic one
    np.testing.assert_allclose(grid.grid_spacing, (0.1, 0.25))
    bounded = Grid.from_params(params)
    np.testing.assert_allclose(bounded.grid_spacing, (0.1, 2.0 / 7))
    flags = Grid.from_params(params, [True, False], num_ghost_points=1)
    assert flags.num_gridpoints_local_with_ghosts == (13, 10)


def test_from_params_takes_the_groups_decomposition() -> None:
    params = _Params(
        ndim=1,
        lower_bound=(0.0,),
        upper_bound=(1.0,),
        num_gridpoints=5,
        domain_decomposition=[True],
    )
    grid = Grid.from_params(params, comm=MPI.COMM_WORLD)
    assert grid.num_gridpoints == (5,)
    np.testing.assert_allclose(grid.grid_spacing, (0.25,))


def test_periodic_flags_must_match_the_axes() -> None:
    assert periodic_flags(None, 2) == (False, False)
    assert periodic_flags(_Walls(), 2) == (False, True)
    with pytest.raises(ValueError, match="2 axes, the periodic flags 3"):
        periodic_flags([True, True, False], 2)
    assert not isinstance(object(), GridParams)
