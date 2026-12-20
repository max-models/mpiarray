"""Process grid of the MPI ranks and the physical subdomain each one owns.

The process grid decides which rank owns which part of the domain. It is used for
particles (`DomainDecomposition.owner_ranks`) and, through
`DomainDecomposition.layout`, for the `mpiarray.DistributedArray` of the
fields, so that markers and fields agree on who owns what.

`DomainDecomposition.preview` builds the decomposition of a parallel run
without a communicator, for inspection and planning; plasma-plots'
`plasma_plots.geometry.plot_decomposition` draws its subdomains.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal, Protocol, runtime_checkable

import cunumpy as xp
import numpy as np
from maybempi import MPI
from methodcard import method

import mpiarray as mpa

Layout = Literal["component_major", "particle_major"]
"""Axis order of a positions array: ``(ndim, n)`` or ``(n, ndim)``."""


@runtime_checkable
class PositionDecomposition(Protocol):
    """What a particle container needs from a decomposition of physical space.

    The bounds of the domain are already bound in, so a container only passes
    positions. ``positions`` have shape ``(ndim, n)`` (component-major). This is
    the structural interface of the object returned by
    `DomainDecomposition.position_decomposition`; other decompositions
    can implement it without importing mpiarray.
    """

    @property
    def comm(self) -> Any:
        """The communicator of the decomposition."""
        ...

    @property
    def rank(self) -> int:
        """This rank."""
        ...

    @property
    def size(self) -> int:
        """The number of ranks."""
        ...

    def owners(self, positions: Any) -> Any:
        """Return the rank owning each position, as an integer array of shape ``(n,)``."""
        ...

    def owned_mask(self, positions: Any) -> Any:
        """Return a boolean array: which positions this rank owns."""
        ...

    def owned_bounds(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the per-axis (lower, upper, last) bounds of `owned_mask`."""
        ...


class _BoundPositionDecomposition:
    """A `DomainDecomposition` with the grid bounds bound in."""

    def __init__(
        self,
        decomposition: DomainDecomposition,
        lower_bound: tuple[float, ...],
        upper_bound: tuple[float, ...],
        num_gridpoints: tuple[int, ...],
    ) -> None:
        decomposition._check_grid(lower_bound, upper_bound, num_gridpoints)
        self._decomposition = decomposition
        self._grid = (
            tuple(float(v) for v in lower_bound),
            tuple(float(v) for v in upper_bound),
            tuple(int(v) for v in num_gridpoints),
        )

    @property
    def comm(self) -> MPI.Comm | None:
        """Return the communicator of the decomposition."""
        return self._decomposition.comm

    @property
    def rank(self) -> int:
        """Return this rank."""
        return self._decomposition.mpi_rank

    @property
    def size(self) -> int:
        """Return the number of ranks."""
        return self._decomposition.mpi_size

    def owners(self, positions: Any, layout: Layout = "component_major") -> Any:
        """Return the owning rank of every position (see ``DomainDecomposition.owner_ranks``)."""
        return self._decomposition.owner_ranks(positions, *self._grid, layout=layout)

    def owned_mask(self, positions: Any, layout: Layout = "component_major") -> Any:
        """Return which positions this rank owns (see ``DomainDecomposition.owned_mask``)."""
        return self._decomposition.owned_mask(positions, *self._grid, layout=layout)

    @property
    def neighbours(self) -> tuple[int, ...]:
        """Return the ranks whose blocks touch this one (see ``DomainDecomposition.adjacent_ranks``).

        What `mpiarray.migrate` takes as ``neighbours``: a position that moved by
        less than a block lands on one of them.
        """
        return self._decomposition.adjacent_ranks

    def owned_bounds(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(lower, upper, last)`` for a branch-free ``owned_mask`` test.

        One entry per axis: a position ``x`` on axis ``d`` is owned along that
        axis when ``not (x < lower[d])`` and (``last[d]`` or ``x < upper[d]``).
        With ``lower`` -inf where the first block owns everything below and
        ``upper`` +inf (``last`` 1) where the last block owns everything above,
        this is exactly `owned_mask`, including out-of-range positions and NaN
        (owned only along a last block). All axes together give
        ``owned_mask(positions)``; kernels compare the rows directly with these
        bounds instead of a pass in Python.
        """
        lower_bound, upper_bound, num_gridpoints = self._grid
        ndim = len(lower_bound)
        lower = np.full(ndim, -np.inf)
        upper = np.full(ndim, np.inf)
        last = np.ones(ndim, dtype=np.int64)
        decomposition = self._decomposition
        for dim, num_procs in enumerate(decomposition.proc_sizes):
            if num_procs == 1 or decomposition.replicated:
                continue
            edges = decomposition.subdomain_edges(
                dim,
                float(lower_bound[dim]),
                float(upper_bound[dim]),
                int(num_gridpoints[dim]),
            )
            coord = decomposition.proc_coord[dim]
            if coord > 0:
                lower[dim] = edges[coord]
            if coord < num_procs - 1:
                upper[dim] = edges[coord + 1]
                last[dim] = 0
        return lower, upper, last


@method(
    equations={
        "search": r"P_i = \operatorname{round}\!\big(S_\mathrm{rem}^{1/k}\big), \text{ lowered until } P_i \mid S_\mathrm{rem}; \qquad S_\mathrm{rem} \leftarrow S_\mathrm{rem} / P_i, \quad k \leftarrow k - 1",
    },
    assumptions=(
        r"$S$ ranks, $k$ the number of active (decomposed) axes, taken in order with $S_\mathrm{rem} = S$ at the start",
        r"the last active axis gets $S_\mathrm{rem}$, so $\prod P_i = S$ and the search never restarts or fails",
        "no axis decomposed: all ranks on the first decomposed axis (all ones when none is)",
        r"not balanced across axes: 6 ranks in 3D give $(2, 1, 3)$, 16 give $(2, 2, 4)$",
    ),
)
def _balanced_cuts(profile: np.ndarray, chunks: int, minimum: int) -> tuple[int, ...]:
    """Cut points ``(0, ..., n)`` giving ``chunks`` blocks of about equal weight."""
    length = len(profile)
    if length < chunks * minimum:
        raise ValueError(
            f"{length} nodes cannot be cut into {chunks} blocks of at least {minimum}"
        )
    if (profile < 0).any():
        raise ValueError("weights must not be negative")
    cumulative = np.concatenate([[0.0], np.cumsum(profile)])
    if cumulative[-1] == 0.0:
        return (
            *(mpa.chunk_bounds(length, chunks, c)[0] for c in range(chunks)),
            length,
        )
    cuts = [0]
    for k in range(1, chunks):
        target = cumulative[-1] * k / chunks
        cut = int(np.searchsorted(cumulative, target))
        if cut > 0 and abs(cumulative[cut - 1] - target) <= abs(
            cumulative[cut] - target
        ):
            cut -= 1
        cuts.append(min(max(cut, cuts[-1] + minimum), length - (chunks - k) * minimum))
    return (*cuts, length)


@method(
    equations={
        "rank": r"\text{rank} = \sum_i c_i \prod_{j > i} P_j",
        "neighbours": r"c_i \pm 1, \text{ wrapped modulo } P_i \text{ on a periodic axis, else } \texttt{MPI.PROC\_NULL}",
        "node_cuts": r"\mathrm{cut}_c = c \left\lfloor \frac{N_i}{P_i} \right\rfloor + \min(c, N_i \bmod P_i), \qquad \text{block } c \text{ owns nodes } [\mathrm{cut}_c, \mathrm{cut}_{c+1})",
        "edges": r"e_c = l + \mathrm{cut}_c\, h, \qquad e_0 = l, \quad e_{P_i} = u, \qquad \text{block } c \text{ owns } [e_c, e_{c+1})",
        "owner": r"c_i(x) = \#\{k = 1, \dots, P_i - 1 : e_k \le x_i\}",
    },
    assumptions=(
        r"the process grid $P$ from `calculate_proc_sizes`; row-major ranks, as mpiarray places them",
        r"$h$ over $N - 1$ cells on a bounded axis, $N$ on a periodic one; the first $N_i \bmod P_i$ blocks are one node longer (mpiarray's `chunk_bounds`)",
        r"a position below $l$ goes to block 0, one at or above $e_{P-1}$ (also $u$ and NaN) to the last block",
        "replicated (more than one rank, one block): every rank holds everything at process coordinate 0; its neighbours are itself on periodic axes",
        "fields (`layout`) and markers (`owner_ranks`) share the one split",
    ),
    components=("mpiarray.domain_decomposition.calculate_proc_sizes",),
)
class DomainDecomposition:
    """Represent the MPI process grid of a decomposed domain."""

    def _calculate_neighbor_ranks(self) -> list[tuple[int, int]]:
        """Return this rank's two neighbours on each axis of the process grid.

        Given a Cartesian decomposition of MPI ranks and this rank, compute the
        neighbor ranks in each dimension.

        Returns:
        -------
        neighbor_ranks : List[Tuple[int, int]]
            For each dim i, a tuple (left_rank, right_rank). If you're at the
            boundary on the left (resp. right), left_rank (resp. right_rank)
            is MPI.PROC_NULL.
        """
        proc_sizes = self.proc_sizes
        rank = self.mpi_rank

        ndim = len(proc_sizes)
        # compute strides so that flat_rank = sum(coords[i] * strides[i])
        strides = [math.prod(proc_sizes[i + 1 :]) for i in range(ndim)]

        # decode flat rank → multi‐dim coords
        coords = []
        rem = rank
        for i in range(ndim):
            stride = strides[i]
            c = rem // stride
            coords.append(c)
            rem %= stride

        def rank_from_coords(process_coords: list[int]) -> int:
            """Convert process coordinates to a flat MPI rank."""
            return sum(process_coords[j] * strides[j] for j in range(ndim))

        neighbors = []
        for i in range(ndim):
            # LEFT neighbor
            if coords[i] > 0:
                left_coords = coords.copy()
                left_coords[i] -= 1
                left_rank = rank_from_coords(left_coords)
            else:
                if self.periodic[i]:
                    left_coords = coords.copy()
                    left_coords[i] = proc_sizes[i] - 1
                    left_rank = rank_from_coords(left_coords)
                else:
                    left_rank = MPI.PROC_NULL

            # RIGHT neighbor
            if coords[i] < proc_sizes[i] - 1:
                right_coords = coords.copy()
                right_coords[i] += 1
                right_rank = rank_from_coords(right_coords)
            else:
                if self.periodic[i]:
                    right_coords = coords.copy()
                    right_coords[i] = 0
                    right_rank = rank_from_coords(right_coords)
                else:
                    right_rank = MPI.PROC_NULL

            neighbors.append((left_rank, right_rank))

        return neighbors

    def _calculate_proc_sizes(self) -> list[int]:
        """Return the number of processes on each axis.

        Calculated from the total number of processes and the domain decomposition flags.

        Args:
            size: Total number of MPI processes.
            domain_decomposition: List of booleans indicating whether to decompose
                                along each dimension (e.g., [True, True, False]
                                for decomposing in x and y but not z in 3D).

        Returns:
            proc_sizes: List of integers indicating the number of processes in each
                        dimension, matching the length of domain_decomposition.
                        For example: [2, 6, 1] for 12 processes in a 2x6 grid in 3D.

        Raises:
            ValueError: If the size cannot be evenly distributed among any set of requested dimensions.
        """
        size = self.mpi_size
        domain_decomposition = self.decompose

        ndim = self.ndim
        proc_sizes = [1] * ndim  # Initialize proc_sizes with 1 in each dimension

        # Priority Decomposition: Start with all requested dimensions
        active_decomposition = domain_decomposition[:]

        while True:
            # Calculate the target number of processes per active dimension
            decompose_dims = sum(active_decomposition)

            if decompose_dims == 0:
                # No decomposable dimensions left, fallback to 1D decomposition
                proc_sizes = [1] * ndim
                for i in range(ndim):
                    if domain_decomposition[i]:
                        proc_sizes[i] = size
                        break
                return proc_sizes

            # Reset proc_sizes and remaining_size for current attempt
            proc_sizes = [1] * ndim
            remaining_size = size

            for i in range(ndim):
                if active_decomposition[i]:
                    # Calculate the approximate target number of processes in this dimension
                    target_procs = round(remaining_size ** (1 / decompose_dims))

                    # Adjust target_procs to be a divisor of the remaining_size
                    while remaining_size % target_procs != 0 and target_procs > 1:
                        target_procs -= 1

                    # Assign the calculated target_procs to this dimension
                    proc_sizes[i] = target_procs
                    remaining_size //= target_procs
                    decompose_dims -= 1

            # Check if the decomposition works
            product_of_procs = math.prod(
                [proc_sizes[i] for i in range(ndim) if active_decomposition[i]],
            )

            if product_of_procs == size:
                return proc_sizes

            # If not, disable the last dimension in active_decomposition and try again
            for j in reversed(range(ndim)):
                if active_decomposition[j]:
                    active_decomposition[j] = False
                    break

    def _setup(
        self,
        comm: MPI.Comm | None,
        size: int,
        rank: int,
        decompose: Sequence[bool] | None,
        periodic: Sequence[bool] | None,
        ndim: int | None,
        proc_sizes: list[int] | None = None,
    ) -> None:
        """Build the process grid of ``size`` ranks, as seen from ``rank``."""
        self._comm = comm
        self._mpi_size = size
        self._mpi_rank = rank
        self._bound: dict[tuple, _BoundPositionDecomposition] = {}

        assert ndim is not None or decompose is not None, (
            "DomainDecomposition must take either ndim or decompose!"
        )

        if ndim is None:
            assert decompose is not None
            ndim = len(decompose)
        self._ndim = ndim

        if decompose is None:
            self._decompose = [True] * self.ndim
        else:
            self._decompose = list(decompose)
        assert len(self.decompose) == self.ndim

        self._periodic = (
            (False,) * self.ndim
            if periodic is None
            else tuple(bool(p) for p in periodic)
        )
        assert len(self.periodic) == self.ndim

        # explicit node cuts of one grid shape (`set_node_cuts`), else even
        self._explicit_cuts: tuple[tuple[int, ...], tuple] | None = None
        if proc_sizes is None:
            self._proc_sizes = self._calculate_proc_sizes()
        else:
            self._proc_sizes = list(proc_sizes)

        # With no decomposed axis the process grid has a single slot and every
        # rank holds the whole domain; all ranks then share process coordinate 0.
        self._replicated = self.mpi_size > 1 and math.prod(self.proc_sizes) == 1

        # Ranks are placed row-major on the process grid, as mpiarray does.
        if self.replicated:
            self._neighbour_ranks = [
                (
                    (self.mpi_rank, self.mpi_rank)
                    if is_periodic
                    else (MPI.PROC_NULL, MPI.PROC_NULL)
                )
                for is_periodic in self.periodic
            ]
        else:
            self._neighbour_ranks = self._calculate_neighbor_ranks()

    def __init__(
        self,
        comm: MPI.Comm | None,
        decompose: Sequence[bool] | None = None,
        periodic: Sequence[bool] | None = None,
        ndim: int | None = None,
    ) -> None:
        """Initialize the process grid of ``comm`` for the decomposed axes.

        Without a communicator (``comm=None``) there is a single process. To
        inspect the split of a parallel run without one, use `preview`.
        """
        if comm is None:
            size, rank = 1, 0
        else:
            size, rank = comm.Get_size(), comm.Get_rank()
        self._setup(comm, size, rank, decompose, periodic, ndim)

    @classmethod
    def preview(
        cls,
        size: int | None = None,
        *,
        proc_sizes: Sequence[int] | None = None,
        decompose: Sequence[bool] | None = None,
        periodic: Sequence[bool] | None = None,
        ndim: int | None = None,
        rank: int = 0,
    ) -> DomainDecomposition:
        """Return the decomposition a ``size``-rank run would use, without a communicator.

        This is for inspection and planning, e.g. to draw the subdomains in
        the docs (plasma-plots' `plot_decomposition`) or to check the local array
        sizes of a run before launching it. Nothing communicates: the result
        has no communicator (``comm`` is ``None``) and `layout` raises.

        With ``size``, the processes per axis are chosen exactly as for a
        communicator of that size, so ``proc_sizes``, the index ranges and the
        subdomains are those of the real run. Alternatively, ``proc_sizes``
        fixes the processes per axis directly (the axes with more than one are
        then the decomposed ones, unless ``decompose`` says otherwise).

        The decomposition is seen from ``rank`` (``mpi_rank``,
        ``neighbour_ranks``, ``proc_coord``, ``owned_mask``). The read-only
        queries that take a rank, or return one per position, work for every
        rank: `get_index_bounds`, `subdomain_bounds`,
        `subdomain_boxes`, `get_proc_coord`, `owner_ranks`.

        Example:
            >>> preview = DomainDecomposition.preview(8, decompose=[True] * 3)
            >>> preview.proc_sizes
            [2, 2, 2]
            >>> preview.get_index_bounds((9, 9, 9), rank=7)
            [(5, 9), (5, 9), (5, 9)]
        """
        if proc_sizes is not None:
            proc_sizes = [int(p) for p in proc_sizes]
            if any(p < 1 for p in proc_sizes):
                raise ValueError(f"proc_sizes must be positive, got {proc_sizes}")
            if ndim is not None and ndim != len(proc_sizes):
                raise ValueError(f"proc_sizes {proc_sizes} do not have {ndim} axes")
            ndim = len(proc_sizes)
            if decompose is None:
                decompose = [p > 1 for p in proc_sizes]
            if any(p > 1 and not d for p, d in zip(proc_sizes, decompose, strict=True)):
                raise ValueError(
                    f"proc_sizes {proc_sizes} split an axis that decompose "
                    f"{list(decompose)} does not"
                )
            total = math.prod(proc_sizes)
            if size is None:
                size = total
            elif total not in (1, size):
                raise ValueError(f"proc_sizes {proc_sizes} do not multiply to {size}")
        if size is None:
            raise ValueError("Pass size or proc_sizes")
        if size < 1:
            raise ValueError(f"size must be positive, got {size}")
        if not 0 <= rank < size:
            raise ValueError(f"rank {rank} is not in [0, {size})")
        decomposition = cls.__new__(cls)
        decomposition._setup(
            None,
            int(size),
            int(rank),
            None if decompose is None else list(decompose),
            None if periodic is None else tuple(periodic),
            ndim,
            proc_sizes,
        )
        return decomposition

    def layout(
        self,
        shape: tuple[int, ...],
        halo: int | Sequence[int] = 0,
        periodic: Sequence[bool] | None = None,
    ) -> mpa.Layout:
        """Return the `mpiarray.Layout` of an array of ``shape`` on this process grid.

        Axes after ``ndim`` (for example the component axis of a field) are not
        split. ``periodic`` defaults to this decomposition's flags, padded with
        ``False`` for the extra axes.
        """
        extra = len(shape) - self.ndim
        if extra < 0:
            raise ValueError(f"shape {shape} has fewer than {self.ndim} axes")
        if periodic is None:
            periodic = (*self.periodic, *([False] * extra))
        if self.is_preview:
            raise ValueError(
                "A preview has no communicator, so it has no array layout; use "
                "get_index_bounds() or node_cuts() for the index ranges"
            )
        comm = MPI.COMM_SELF if self.comm is None else self.comm
        if self.replicated:
            # No axis is split: every rank holds the whole array.
            return mpa.Layout(
                shape, comm=comm, split=None, halo=halo, periodic=periodic
            )
        explicit = self._explicit_cuts
        if explicit is not None and tuple(shape[: self.ndim]) == explicit[0]:
            # the cuts set for this grid (`set_node_cuts`)
            return mpa.Layout(
                shape,
                comm=comm,
                halo=halo,
                periodic=periodic,
                bounds=(*explicit[1], *([None] * extra)),
            )
        return mpa.Layout(
            shape,
            comm=comm,
            halo=halo,
            periodic=periodic,
            process_grid=(*self.proc_sizes, *([1] * extra)),
        )

    def node_cuts(self, shape: Sequence[int]) -> tuple[tuple[int, ...] | None, ...]:
        """Return where the blocks of a grid of ``shape`` nodes start and end, per axis.

        ``(0, c1, ..., n)`` along a split axis (process coordinate ``c`` owns
        nodes ``cuts[c] <= i < cuts[c + 1]``), ``None`` along the others. This
        is the one split of the grid: the field arrays (`layout`), the
        solver's matrix rows and the markers (`subdomain_edges`) all
        follow it.
        """
        if len(shape) != self.ndim:
            raise ValueError(f"Expected a shape with {self.ndim} axes, got {shape}")
        explicit = self._explicit_cuts
        if explicit is not None and tuple(int(n) for n in shape) == explicit[0]:
            return explicit[1]
        cuts: list[tuple[int, ...] | None] = []
        for length, num_procs in zip(shape, self.proc_sizes, strict=True):
            if num_procs == 1 or self.replicated:
                cuts.append(None)
                continue
            starts = [
                mpa.chunk_bounds(int(length), num_procs, c)[0] for c in range(num_procs)
            ]
            cuts.append((*starts, int(length)))
        return tuple(cuts)

    def get_proc_coord(self, rank: int) -> tuple[int, ...]:
        """Return process coordinates for one rank."""
        if self.replicated:
            rank = 0
        coords = []
        for size in reversed(self.proc_sizes):
            coords.append(rank % size)
            rank //= size
        return tuple(reversed(coords))

    def rank_from_proc_coord(self, proc_coord: tuple[int, ...]) -> int:
        """Return the flat MPI rank for process coordinates."""
        if len(proc_coord) != self.ndim:
            raise ValueError(f"Expected {self.ndim} process coordinates")
        strides = [math.prod(self.proc_sizes[i + 1 :]) for i in range(self.ndim)]
        return int(sum(proc_coord[i] * strides[i] for i in range(self.ndim)))

    def get_index_bounds(
        self,
        shape: tuple[int, ...],
        rank: int | None = None,
    ) -> list[tuple[int, int]]:
        """Return global index bounds for one rank over a decomposed shape."""
        if rank is None:
            rank = self.mpi_rank
        if len(shape) != self.ndim:
            raise ValueError(f"Expected shape with {self.ndim} dimensions")
        coord = self.get_proc_coord(rank)
        cuts = self.node_cuts(shape)
        return [
            (0, int(length))
            if axis_cuts is None
            else (int(axis_cuts[c]), int(axis_cuts[c + 1]))
            for length, axis_cuts, c in zip(shape, cuts, coord, strict=True)
        ]

    def subdomain_edges(
        self, dim: int, lower: float, upper: float, num_nodes: int
    ) -> list[float]:
        """Return the ``proc_sizes[dim] + 1`` edges of the subdomains along one axis.

        The edges sit on the nodes where `node_cuts` splits the
        ``num_nodes`` nodes of the axis (``n - 1`` cells over ``[lower,
        upper]``, ``n`` on a periodic axis). Process coordinate ``c`` owns
        ``[edges[c], edges[c + 1])``, the cells whose lower node it owns; the
        last one also owns ``upper`` and everything beyond, the first
        everything below ``lower`` (see `owner_ranks`).
        """
        num_procs = self.proc_sizes[dim]
        if num_procs == 1 or self.replicated:
            return [lower, upper]
        cells = num_nodes if self.periodic[dim] else num_nodes - 1
        spacing = (upper - lower) / cells
        shape = [int(num_nodes)] * self.ndim
        explicit = self._explicit_cuts
        if explicit is not None:
            shape = list(explicit[0])
            shape[dim] = int(num_nodes)
        axis_cuts = self.node_cuts(tuple(shape))[dim]
        assert axis_cuts is not None  # a split axis (more than one process) has cuts
        starts = axis_cuts[:-1]
        return [lower + start * spacing for start in starts] + [upper]

    def set_node_cuts(
        self,
        shape: Sequence[int],
        cuts: Sequence[Sequence[int] | None] | None,
    ) -> None:
        """Split a grid of ``shape`` nodes at ``cuts`` instead of evenly; ``None`` resets.

        ``cuts`` has, per axis, ``None`` (an axis not split) or the node indices
        ``(0, c1, ..., n)`` where the blocks start and end, one block per
        process along that axis (`proc_sizes`), each holding at least one node.
        From then on `node_cuts`, `get_index_bounds`, `layout`,
        `subdomain_edges`, `owner_ranks` and the position decompositions
        follow them for this grid (an array of another shape keeps the even
        split). Make balanced cuts with `balanced_node_cuts`. Every rank must
        set the same cuts: arrays laid out before keep their old blocks (move
        them with ``DistributedArray.redistribute``).
        """
        if cuts is None:
            self._explicit_cuts = None
            return
        shape = tuple(int(n) for n in shape)
        if len(shape) != self.ndim or len(cuts) != self.ndim:
            raise ValueError(f"shape and cuts need {self.ndim} axes")
        checked: list[tuple[int, ...] | None] = []
        for axis, (axis_cuts, length, procs) in enumerate(
            zip(cuts, shape, self.proc_sizes, strict=True)
        ):
            split = procs > 1 and not self.replicated
            if axis_cuts is None:
                if split:
                    raise ValueError(f"axis {axis} is split over {procs} ranks")
                checked.append(None)
                continue
            axis_cuts = tuple(int(c) for c in axis_cuts)
            if (
                not split
                or len(axis_cuts) != procs + 1
                or axis_cuts[0] != 0
                or axis_cuts[-1] != length
                or any(b <= a for a, b in zip(axis_cuts, axis_cuts[1:], strict=False))
            ):
                raise ValueError(
                    f"cuts {axis_cuts} along axis {axis} must increase from 0 to "
                    f"{length} in {procs} blocks of at least one node"
                )
            checked.append(axis_cuts)
        self._explicit_cuts = (shape, tuple(checked))

    def balanced_node_cuts(
        self,
        shape: Sequence[int],
        weights: Any,
        minimum: int = 1,
    ) -> tuple[tuple[int, ...] | None, ...]:
        """Cuts of a grid of ``shape`` nodes that give each block about equal ``weights``.

        ``weights`` is an array of ``shape`` (a cost per node, such as the
        markers whose cell starts there), summed over the other axes; or one 1-D
        profile per axis (``None`` for an axis not split). Each split axis is cut
        so that its blocks carry about the same total, each at least ``minimum``
        nodes long. Pass the result to `set_node_cuts`.
        """
        shape = tuple(int(n) for n in shape)
        if len(shape) != self.ndim:
            raise ValueError(f"Expected a shape with {self.ndim} axes, got {shape}")
        if isinstance(weights, (list, tuple)):
            profiles = [None if w is None else np.asarray(w, float) for w in weights]
        else:
            array = np.asarray(weights, dtype=float)
            if array.shape != shape:
                raise ValueError(f"weights of shape {array.shape}, not {shape}")
            profiles = [
                array.sum(axis=tuple(a for a in range(self.ndim) if a != axis))
                for axis in range(self.ndim)
            ]
        cuts: list[tuple[int, ...] | None] = []
        for axis, (length, procs) in enumerate(
            zip(shape, self.proc_sizes, strict=True)
        ):
            if procs == 1 or self.replicated:
                cuts.append(None)
                continue
            profile = profiles[axis]
            if profile is None or profile.shape != (length,):
                raise ValueError(f"no weight profile of {length} nodes on axis {axis}")
            cuts.append(_balanced_cuts(profile, procs, minimum))
        return tuple(cuts)

    def subdomain_bounds(
        self,
        rank: int,
        lower_bound: tuple[float, ...],
        upper_bound: tuple[float, ...],
        num_gridpoints: tuple[int, ...],
    ) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Return the physical ``(lower, upper)`` corners of one rank's subdomain."""
        proc_coord = self.get_proc_coord(rank)
        lower = []
        upper = []
        for dim in range(self.ndim):
            edges = self.subdomain_edges(
                dim,
                float(lower_bound[dim]),
                float(upper_bound[dim]),
                int(num_gridpoints[dim]),
            )
            lower.append(edges[proc_coord[dim]])
            upper.append(edges[proc_coord[dim] + 1])
        return tuple(lower), tuple(upper)

    def _check_grid(
        self,
        lower_bound: Sequence[float],
        upper_bound: Sequence[float],
        num_gridpoints: Sequence[int],
    ) -> None:
        """Raise if the grid description does not have ``ndim`` entries."""
        if len(lower_bound) != self.ndim or len(upper_bound) != self.ndim:
            raise ValueError("Bounds must match decomposition dimensions")
        if len(num_gridpoints) != self.ndim:
            raise ValueError("num_gridpoints must match decomposition dimensions")

    def subdomain_boxes(
        self,
        lower_bound: Sequence[float],
        upper_bound: Sequence[float],
        num_gridpoints: Sequence[int],
    ) -> list[tuple[tuple[float, ...], tuple[float, ...]]]:
        """Return the physical ``(lower, upper)`` corners of every rank's subdomain.

        Entry ``r`` is `subdomain_bounds` of rank ``r``, for all
        ``mpi_size`` ranks. The boxes tile the domain without gaps or overlaps
        (when no axis is decomposed, every rank holds the whole domain).
        """
        self._check_grid(lower_bound, upper_bound, num_gridpoints)
        grid = (tuple(lower_bound), tuple(upper_bound), tuple(num_gridpoints))
        return [self.subdomain_bounds(rank, *grid) for rank in range(self.mpi_size)]

    def _components(self, positions: Any, layout: Layout) -> Any:
        """Return ``positions`` as a float ``(ndim, n)`` array on the active backend."""
        if layout not in ("component_major", "particle_major"):
            raise ValueError(
                f"layout must be 'component_major' or 'particle_major', got {layout!r}"
            )
        positions = xp.asarray(positions, dtype=float)
        if positions.ndim != 2:
            raise ValueError(f"positions must be 2D, got shape {positions.shape}")
        if layout == "particle_major":
            positions = positions.T
        if positions.shape[0] != self.ndim:
            raise ValueError(
                f"positions have {positions.shape[0]} components for layout "
                f"{layout!r}, expected {self.ndim}"
            )
        return positions

    def owner_ranks(
        self,
        positions: Any,
        lower_bound: Sequence[float],
        upper_bound: Sequence[float],
        num_gridpoints: Sequence[int],
        layout: Layout = "component_major",
    ) -> Any:
        """Return the rank owning each position, vectorised.

        ``positions`` is a NumPy or CuPy array (whatever the active cunumpy
        backend is) of shape ``(ndim, n)`` for ``layout="component_major"``
        (the default, the layout of the marker arrays) or ``(n, ndim)`` for
        ``layout="particle_major"``. The layout is never guessed, so ``n ==
        ndim`` is not ambiguous. The result is an ``int64`` array of shape
        ``(n,)`` in the same memory as ``positions``; ranks are row-major over
        `proc_sizes`.

        Along each axis the subdomains are the blocks of
        `subdomain_edges`: block ``c`` owns ``[edges[c], edges[c + 1])``.
        **Out-of-range rule**: a position below the lower bound belongs to the
        first block and one at or above the upper edge (including exactly the
        upper bound) to the last block, that is, the block index is clipped into
        ``[0, proc_sizes - 1]`` per axis. A position outside the box is thus
        owned by the nearest subdomain, so it is never shipped across the whole
        domain and exactly one rank owns it; deciding what happens to it (kill,
        reflect, wrap on a periodic axis) is the particle boundary condition's
        job and must happen before the lookup. NaN positions go to the last
        block. Without a decomposed axis every position belongs to rank 0.
        """
        self._check_grid(lower_bound, upper_bound, num_gridpoints)
        positions = self._components(positions, layout)
        owners = xp.zeros(positions.shape[1], dtype=xp.int64)
        for dim, num_procs in enumerate(self.proc_sizes):
            if num_procs == 1 or self.replicated:
                continue
            edges = self.subdomain_edges(
                dim,
                float(lower_bound[dim]),
                float(upper_bound[dim]),
                int(num_gridpoints[dim]),
            )
            # The inner edges split the axis; searchsorted already yields
            # 0 below the first and num_procs - 1 at or above the last.
            coord = xp.searchsorted(
                xp.asarray(edges[1:-1], dtype=float), positions[dim], side="right"
            )
            owners += coord * math.prod(self.proc_sizes[dim + 1 :])
        return owners

    def owned_mask(
        self,
        positions: Any,
        lower_bound: Sequence[float],
        upper_bound: Sequence[float],
        num_gridpoints: Sequence[int],
        layout: Layout = "component_major",
    ) -> Any:
        """Return which positions this rank owns, by the rule of `owner_ranks`.

        Equal to ``owner_ranks(...) == mpi_rank`` (every rank owns everything
        when no axis is decomposed), but only two comparisons per decomposed
        axis against this rank's own edges, which is much cheaper than finding
        every owner when most positions stay put.
        """
        self._check_grid(lower_bound, upper_bound, num_gridpoints)
        positions = self._components(positions, layout)
        owned = xp.ones(positions.shape[1], dtype=bool)
        coords = self.proc_coord
        for dim, num_procs in enumerate(self.proc_sizes):
            if num_procs == 1 or self.replicated:
                continue
            edges = self.subdomain_edges(
                dim,
                float(lower_bound[dim]),
                float(upper_bound[dim]),
                int(num_gridpoints[dim]),
            )
            coord = coords[dim]
            column = positions[dim]
            last = num_procs - 1
            if coord > 0:
                # ``~(<)`` rather than ``>=`` keeps NaN on the last block.
                owned &= (
                    ~(column < edges[coord])
                    if coord == last
                    else (column >= edges[coord])
                )
            if coord < last:
                owned &= column < edges[coord + 1]
        return owned

    def owner_rank_for_position(
        self,
        position: Sequence[float] | np.ndarray,
        lower_bound: tuple[float, ...],
        upper_bound: tuple[float, ...],
        num_gridpoints: tuple[int, ...],
    ) -> int:
        """Return the rank owning one physical position (see `owner_ranks`)."""
        self._check_grid(lower_bound, upper_bound, num_gridpoints)
        point = xp.asarray(position, dtype=float).reshape(-1, 1)
        owners = self.owner_ranks(point, lower_bound, upper_bound, num_gridpoints)
        return int(owners[0])

    def position_decomposition(
        self,
        lower_bound: Sequence[float],
        upper_bound: Sequence[float],
        num_gridpoints: Sequence[int],
    ) -> PositionDecomposition:
        """Return this decomposition with the grid bounds bound in.

        The result implements `PositionDecomposition` (``comm``,
        ``rank``, ``size``, ``owners(positions)``, ``owned_mask(positions)``),
        which is what a particle container needs; it does not change when the
        bounds argument sequences are mutated afterwards. The same grid gives the
        same object, so the containers of several species can tell that they share
        a decomposition (and migrate together).
        """
        key = (
            tuple(float(v) for v in lower_bound),
            tuple(float(v) for v in upper_bound),
            tuple(int(v) for v in num_gridpoints),
        )
        bound = self._bound.get(key)
        if bound is None:
            bound = _BoundPositionDecomposition(self, *key)
            self._bound[key] = bound
        return bound

    @property
    def comm(self) -> MPI.Comm | None:
        """Return the MPI communicator."""
        return self._comm

    @property
    def mpi_size(self) -> int:
        """Return the MPI size."""
        return self._mpi_size

    @property
    def mpi_rank(self) -> int:
        """Return the MPI rank."""
        return self._mpi_rank

    @property
    def ndim(self) -> int:
        """Return the number of spatial dimensions."""
        return self._ndim

    @property
    def decompose(self) -> list[bool]:
        """Return flags indicating decomposed axes."""
        return self._decompose

    @property
    def is_preview(self) -> bool:
        """Return whether this is a `preview` of several ranks, without a communicator."""
        return self.comm is None and self.mpi_size > 1

    @property
    def replicated(self) -> bool:
        """Return whether every rank holds the whole domain (no decomposed axis)."""
        return self._replicated

    @property
    def proc_sizes(self) -> list[int]:
        """Return process counts along each axis."""
        return self._proc_sizes

    @property
    def proc_coord(self) -> tuple[int, ...]:
        """Return this rank process coordinates."""
        return self.get_proc_coord(self.mpi_rank)

    @property
    def neighbour_ranks(self) -> list[tuple[int, int]]:
        """Return neighboring MPI ranks."""
        return self._neighbour_ranks

    @property
    def adjacent_ranks(self) -> tuple[int, ...]:
        """Return the other ranks whose blocks touch this rank's, also at an edge or a corner.

        The blocks at process coordinates that differ from this rank's by at
        most one on every axis (wrapped on a periodic axis, cut off at a bounded
        one): up to 2 in 1D, 8 in 2D and 26 in 3D, fewer on a short axis where
        both sides are the same block. Sorted, without this rank; empty when no
        axis is decomposed (every rank holds everything).
        """
        if self.replicated:
            return ()
        coord = self.proc_coord
        found = set()
        for offset in np.ndindex(*([3] * self.ndim)):
            other = []
            for axis, step in enumerate(offset):
                c, n = coord[axis] + step - 1, self.proc_sizes[axis]
                if self.periodic[axis]:
                    c %= n
                elif not 0 <= c < n:
                    break
                other.append(c)
            else:
                found.add(self.rank_from_proc_coord(tuple(other)))
        found.discard(self.mpi_rank)
        return tuple(sorted(found))

    @property
    def periodic(self) -> tuple[bool, ...]:
        """Return periodicity flags for each axis."""
        return self._periodic


@method(
    equations={
        "share": r"P_d = \max\{p \le \mathrm{round}(R^{1/k}) : p \mid R\}, \qquad R \leftarrow R / P_d, \quad k \leftarrow k - 1 \text{ over the decomposed axes } d",
        "check": r"\textstyle\prod_d P_d = N, \text{ else the last decomposed axis is dropped and the split tried again}",
    },
    assumptions=(
        r"$N$ the number of ranks, $R$ the ranks still to share, $k$ the decomposed axes left",
        "with no decomposed axis left, the first requested axis takes every rank",
    ),
)
def calculate_proc_sizes(size: int, domain_decomposition: list[bool]) -> list[int]:
    """Return the number of processes on each axis.

    Calculated from the total number of processes and the domain decomposition flags.

    Args:
        size: Total number of MPI processes.
        domain_decomposition: Which axes are split, e.g. ``[True, True, False]``.

    Returns:
        proc_sizes: Number of processes in each dimension, (e.g., [2, 6, 1])

    Raises:
        ValueError: If the size cannot be evenly distributed among any set of requested dimensions.
    """
    ndim = len(domain_decomposition)
    proc_sizes = [1] * ndim  # Initialize proc_sizes with 1 in each dimension

    # Priority Decomposition: Start with all requested dimensions
    active_decomposition = domain_decomposition[:]

    while True:
        # Calculate the target number of processes per active dimension
        decompose_dims = sum(active_decomposition)

        if decompose_dims == 0:
            # No decomposable dimensions left, fallback to 1D decomposition
            proc_sizes = [1] * ndim
            for i in range(ndim):
                if domain_decomposition[i]:
                    proc_sizes[i] = size
                    break
            return proc_sizes

        # Reset proc_sizes and remaining_size for current attempt
        proc_sizes = [1] * ndim
        remaining_size = size

        for i in range(ndim):
            if active_decomposition[i]:
                # Calculate the approximate target number of processes in this dimension
                target_procs = round(remaining_size ** (1 / decompose_dims))

                # Adjust target_procs to be a divisor of the remaining_size
                while remaining_size % target_procs != 0 and target_procs > 1:
                    target_procs -= 1

                # Assign the calculated target_procs to this dimension
                proc_sizes[i] = target_procs
                remaining_size //= target_procs
                decompose_dims -= 1

        # Check if the decomposition works
        product_of_procs = math.prod(
            [proc_sizes[i] for i in range(ndim) if active_decomposition[i]],
        )

        if product_of_procs == size:
            return proc_sizes

        # If not, disable the last dimension in active_decomposition and try again
        for j in reversed(range(ndim)):
            if active_decomposition[j]:
                active_decomposition[j] = False
                break
