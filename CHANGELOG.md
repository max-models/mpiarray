# Changelog

All notable changes to this project are documented in this file and maintained manually. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Changed

- CI: a pull request into `devel` tests Python 3.13 with MPI and 3.10 without. Every Python runs both
  ways every night on `devel` and on pull requests into `main`. A failure of the nightly run opens an
  issue.
- Docs: the figures of the decomposition and layouts guides have one column of panels, to be
  read on a phone.

### Fixed

- Docs: the decomposition guide names the automatic process grid of 12 ranks, 3 × 4 (it said
  4 × 3).

## [0.3.0] - 2026-12-25

### Added

- `migrate` skips the stable destination sort when the rows are already grouped by
  destination (and sends them as they are, without the extra copy the permutation needs).
- Docs: a Tutorials section, with a tutorial on `CopyPlan` and on which rank owns a point on the
  edge between two blocks.
- `_BoundPositionDecomposition.owned_bounds()`: the per-axis `(lower, upper, last)` bounds
  of the same ownership test as `owned_mask`, for kernels that test each marker's position
  without a pass in Python (including out-of-range values and NaN on the last block).
- `Grid.from_params(params, periodic, comm=..., domain_decomposition=..., num_ghost_points=...)`:
  the grid a parameter group declares (`mpiarray.grid.GridParams`, a protocol that
  plasma-params' `UniformGrid` satisfies), periodic along flags or the field conditions'
  `periodic_axes`; `mpiarray.grid.periodic_flags`.
- `Grid`, `BoundingBox` and `DomainDecomposition` (with `PositionDecomposition` and
  `calculate_proc_sizes`), moved from simgeometry: `mpiarray.grid`, `mpiarray.boundingbox`,
  `mpiarray.domain_decomposition`. They do not draw themselves: plasma-plots'
  `plasma_plots.geometry.plot_grid` and `plot_decomposition` draw a grid and the subdomains of
  a decomposition (one box per rank). New dependency: methodcard (the method cards of the grid
  and the decomposition).
- `mpa.RedistributePlan(source, target, dtype)`: moves a rank's block (without halos) from one
  layout to another again and again, as `DistributedArray.redistribute` does once. The parts
  each rank sends and receives are found once and the send and receive buffers kept, so a call
  is one pack, one `Alltoallv` and one unpack; `reverse()` gives the plan back. For the
  transposes of a distributed FFT, which move a block to a pencil and back at every solve: on 4
  ranks a 33 x 64 x 32 block of complex numbers moves in 0.28 ms.
- `DistributedArray.use_storage(storage)`: moves an array's storage, halos included, into a
  given array (e.g. a view into one buffer holding many arrays) and keeps it there; its halo
  exchanges are made anew.
- `mpa.IndexPlan`: moves elements between flat arrays on the ranks of a communicator, one row
  per element (source rank, array and flat index; target rank, array and flat index), by a
  gather, one `Alltoallv` and a scatter (`mode="set"` or `"add"`). Built without exchanging the
  rows (one `alltoall` of counts checks that the ranks agree); the arrays are given to `execute`,
  so one plan serves every field of the same layout. For schedules computed as index arrays,
  such as the halos of an adaptive mesh stored in one flat array per rank.
- `mpa.compute_halos()`, a context in which elementwise operations compute the halo cells too:
  results are the operation applied to the inputs' halo cells, so arrays whose halos were up to
  date stay up to date without another `update_halos`, and in-place operations go over the whole
  storage at once. Only for halos filled from the neighbours, not for values waiting for
  `accumulate_halos`.
- A [Domain decomposition](https://max-models.github.io/mpiarray/guides/decomposition/) guide: how
  the process grid, the cut points, the rank numbering, the neighbours and the halo cells are
  decided, with figures drawn from `Layout` and an interactive explorer.
- Opt-in [scope-profiler](https://github.com/max-models/scope-profiler) regions (named
  `mpiarray.<operation>`, tag `mpiarray`) for halo exchanges, gathers, redistribution,
  reductions, copy plans, particle migration, stencils and I/O. They are off unless the
  application enables the tag, e.g. `sp.setup(enable_tags=["mpiarray"])` or
  `SCOPE_PROFILER_ENABLE_TAGS=mpiarray`. scope-profiler (>=0.7.5) is a new dependency.

### Changed

- Neighbour graph communicators are cached per neighbour set on each communicator (one graph
  per communicator before), so alternating, say, a sparse `migrate` and a halo exchange with
  different peers reuses both graphs instead of freeing and recreating one every call. A
  generation stamp on each cached graph makes the flags `Allreduce` detect when only some
  ranks changed their neighbours and rebuild on every rank together, so ranks whose local
  peers stay the same never reuse a graph from another collective creation; the ring/chain
  alternation on three ranks stays deadlock-free. `Create_dist_graph_adjacent` then runs only
  when a new neighbour set appears, not every step.
- `migrate` packs and distributes rows on the device on CuPy: the destination
  permutation is computed there and the rows are gathered there, and only the
  per-rank counts go to the host (before, the destinations came to the host and
  were sorted in NumPy, and the permutation was copied back). Destination and
  neighbour ranks must be integers (booleans, floats and other kinds raise
  `ValueError` instead of being cast). An input error on one rank now raises on
  every rank without neighbours too (marked by a negative count in the existing
  count `Alltoall`).
- `IndexPlan` exchanges on a graph communicator with `Neighbor_alltoallv` when every rank's
  rows go to a few peers (at most eight, or a strict subset of the other ranks); optional
  `neighbours=` bounds the peers and a row beyond them takes the all-rank path on every rank,
  and `uses_neighbours` reports the path. One `Allreduce` per execute checks input errors on
  every rank and the graph state together.
- `migrate(..., neighbours=...)` exchanges rows with the neighbour ranks only (a graph
  communicator, `Neighbor_alltoall` and `Neighbor_alltoallv`), and with every rank in a call
  where a row goes farther; `DomainDecomposition.adjacent_ranks` gives the neighbours. With
  `neighbours`, an input error on some ranks raises on every rank instead of leaving the
  others waiting.
- `CopyPlan` packs and unpacks with one gather and one scatter per array (flat storage
  indices found when the plan is built; where target boxes overlap only the last copy's write
  is kept) instead of one slice per piece, and lays out its pieces with array operations: on
  the halos of 392 patches (4422 copies) a plan builds in 23 ms instead of 43 ms and executes
  in 0.7 ms instead of 10 ms.
- Faster `CopyPlan` construction: the boxes, blocks and regions of all copies are intersected
  as arrays instead of one copy and one rank at a time; 4422 copies (the halos of 392 patches)
  plan in 43 ms instead of 116 ms. The plans are the same.
- Faster halo exchanges on host storage: each array keeps the persistent MPI requests of its
  exchanges, made by the first one, so later exchanges only start and wait for them. On 4 ranks
  with 16×32×16 blocks, `update_halos(wait=False)` went from 850 to 65 µs and `update_halos()`
  from 157 to 88 µs. Starting an exchange of an array again before `wait()` on the previous one
  now raises.
- Faster elementwise operations: arithmetic and ufuncs on arrays with the same layout (and
  scalars) are computed in one pass over the whole storage, then the halo cells are zeroed, instead
  of a strided pass over the block and a copy into new storage (about 2–3× faster on large
  blocks). Floating-point warnings are not raised there, since the halo cells may hold anything
  (as on CuPy); under `np.errstate(...="raise")` the blocks alone are computed, so errors in
  them still raise.
- Faster in-place operations (`a += b`, `out=`): on C-ordered storage of at least 16384 cells
  with halo cells along more than the first axis, they go over the storage without the first
  axis's halo layers, one contiguous run, and save and restore the other halo cells, which they
  still keep (about 2× faster on 3-D blocks of 64³ cells and more).
- Faster whole-array reductions (`sum`, `min`, `max`, `dot`, `norm`, `all`, `any`, ...): the
  per-rank values are combined with a buffer `Allreduce` instead of a pickled `allreduce` (about
  10× less latency).
- The combined coverage of the serial and MPI runs must be at least 95% (was 100%).
- `__version__` is read from the installed package metadata (`importlib.metadata`), not hardcoded,
  so it can no longer disagree with `pyproject.toml` (the 0.2.1 wheel reported 0.1.0).

### Fixed

- `IndexPlan(mode="add")` adds complex arrays on CuPy, whose `add.at` takes no complex arrays (the
  real and imaginary parts are added one after the other).

## [0.2.1] - 2026-10-20

### Fixed

- The published requirement on cunumpy is `cunumpy>=0.6.3` instead of a git URL, which PyPI rejects
  ("Can't have direct dependency"), so 0.2.0 could not be uploaded. Development environments still
  take cunumpy from its `devel` branch through `[tool.uv.sources]`.

### Added

- `mpa.CopyPlan` and `mpa.copy_boxes`: copy boxes between arrays that live on different
  communicators, all made of ranks of one parent communicator, e.g. the patches of an adaptive
  mesh each on its own ranks. A target box may reach into the target's halo at its walls. The
  plan is built once (one `allgather`) and executed with one `Alltoallv` over the parent.
- PETSc interoperability (`mpiarray.petsc`, needs petsc4py installed separately): `Layout.dmda()`
  builds a `PETSc.DMDA` with exactly the layout's decomposition (cached per layout);
  `DistributedArray.to_petsc()`, `copy_from_petsc()`, `mpa.copy_to_petsc`,
  `mpa.copy_from_petsc` and `mpa.from_petsc` move blocks to and from global vectors;
  `mpa.petsc_numbering` gives the DMDA row of every element for matrix assembly.
- `mpa.block_numbering(shape, cuts)`: the position of every element when blocks are stored
  one after another, allowing empty blocks.

## [0.1.0] - 2026-10-05

### Added

- Package layout with a console entry point and pytest tests.
- Astro + Starlight documentation site with executed tutorials and a generated API reference.
- GitHub Actions for tests, ruff, pyright, tutorials, documentation and PyPI publishing.
