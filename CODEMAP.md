# CODEMAP: mpiarray

mpiarray splits an N-d NumPy/CuPy array into blocks over the ranks of an MPI communicator,
with halo cells around each block, and lets the result be used much like a NumPy array:
elementwise operations stay local, reductions, gathers and global indexing are collective.
It builds on cunumpy (the NumPy/CuPy backend and its MPI buffer helpers), maybempi (mpi4py
under a launcher, a serial stand-in otherwise) and scope-profiler (profiling regions). It is
the storage and decomposition layer under mpifield (field storage), mpiparticles (`migrate`
for particle exchange), patchwork (`CopyPlan` for patch halos), simgeometry (shapes on a `Grid`) and picnic (`Layout`, `zeros`, `migrate`).

## Layout

```
src/mpiarray/
  __init__.py           public API (import mpiarray as mpa); registers the "mpiarray" profiling tag
  layout.py             Layout: how a global shape is cut over ranks; chunk_bounds, process_grid, block_numbering
  distributed_array.py  DistributedArray (the array), HaloUpdate, compute_halos; NumPy protocol tables
  creation.py           zeros/ones/full/empty(_like), array, asarray, arange, linspace, fromfunction, from_local
  _exchange.py          exchange_boxes: the one Alltoallv behind redistribute, axis reductions, selections
  copy.py               CopyPlan / copy_boxes: copy boxes between arrays on different sub-communicators
  index_plan.py         IndexPlan: move elements between flat per-rank arrays by (rank, array, index) rows
  points.py             migrate: send rows of arrays (particles, records) to destination ranks
  io.py                 save/load (.npy via MPI-IO), save_hdf5/load_hdf5 (h5py)
  sparse.py             StencilOperator: fixed-pattern stencil operator, apply() and to_petsc_mat()
  petsc.py              PETSc DMDA with a layout's decomposition, Vec <-> array copies (lazy petsc4py)
  xarray.py             to_xarray: gathered array as an xarray.DataArray (lazy xarray)
  ufuncs.py             module-level aliases of NumPy ufuncs (mpa.sin, mpa.maximum, ...)
  grid.py               Grid: uniform nodes per axis over a BoundingBox, this rank's index bounds
  boundingbox.py        BoundingBox (bounds, communicator, decomposition) and Bounds
  domain_decomposition.py DomainDecomposition: process grid, node cuts, owner ranks; PositionDecomposition
  _normalize.py         ensure_dim_tuple and the type aliases of the grid classes
  _units.py             astropy unit algebra for DistributedArray's optional unit (lazy astropy)
  _mpi.py               MPI module choice, default_comm, MPIARRAY_DEBUG collective checks
  _profiling.py         PROFILE_TAGS = ("mpiarray",)
  tests/unit/           pytest suite (serial and under mpiexec), mpi_scripts/, _mpi_jobs.py
guides/                 Jupyter guides, rendered into the docs and run as tests
tutorials/              Jupyter tutorials, run on one rank for the docs and as tests
docs/                   Astro/Starlight site; hero.py draws docs/src/assets/hero.svg
PETSC.md                design notes and status of the PETSc bridge
rules/                  GitHub ruleset JSON for the devel and main branches
.gitlab-ci.yml          GPU CI (CuPy, on MPCDF GitLab); CPU CI is in .github/workflows/
```

## Main objects

| Name | File | What it does |
|---|---|---|
| `Layout` | `layout.py` | Immutable, compared by value. Global `shape`, process grid (row-major, last axis fastest), per-axis cut points `bounds`, `halo`, `periodic`, `comm`. Per rank: `index_bounds`, `local_shape`, `storage_shape` (block + 2*halo per axis), `interior` (slice of storage without halos), `neighbours` (`PROC_NULL` at walls). Lookups: `owner`, `owners` (vectorized, for particles), `rank_of`, `coord_of`, `index_bounds_of`, `global_slices`, `boundary_values`. Alternative constructors: `Layout.aligned` (cells vs nodes), `Layout.weighted` (load balance). `dmda()` calls `petsc.dmda`. |
| `chunk_bounds`, `process_grid`, `block_numbering` | `layout.py` | Near-even split of one axis; automatic process grid; global numbering of blocks (used by `petsc_numbering`). |
| `DistributedArray` | `distributed_array.py` | Wraps one `Layout` and this rank's storage (`local_with_halos`); `local` is the block view. Halos: `update_halos`, `accumulate_halos`, `clear_halos`. Data movement: `gather`, `to_numpy`, `redistribute`, `rebalance`, `allreduce_replicated`, `get`, `__getitem__`/`__setitem__` with global indices. Reductions: `sum`, `prod`, `min`, `max`, `mean`, `var`, `std`, `all`, `any`, `argmin`, `argmax`, `cumsum`, `cumprod`, `dot`, `vdot`, `norm`. Metadata: `labeled` (dim names), `set_units`/`units`. Interop: `to_xarray`, `to_petsc`, `copy_from_petsc`. |
| `HaloUpdate` | `distributed_array.py` | Handle returned by `update_halos(wait=False)` / `accumulate_halos(wait=False)`; `wait()`, `done`. |
| `compute_halos` | `distributed_array.py` | Context manager: elementwise ops also compute halo cells instead of zeroing them. |
| creation functions | `creation.py` | `zeros`, `ones`, `full`, `empty`, `*_like`, `arange`, `linspace`, `fromfunction` compute only the local block; `array`/`asarray` take the same global data on every rank; `from_local` stacks per-rank pieces. All take `split`, `halo`, `periodic`, `comm`, `process_grid`, `bounds` or `layout` (built by `_make_layout`). |
| `exchange_boxes` | `_exchange.py` | Every rank holds one box of global indices; each gets the parts that fall in its block of a target layout. One `Alltoallv`. |
| `CopyPlan`, `copy_boxes` | `copy.py` | Plan built once (one allgather) from `(source, source_box, target, target_box)` tuples whose arrays may live on different sub-communicators of one parent; `execute()` is one `Alltoallv`. Target boxes may reach into halos at walls. |
| `IndexPlan` | `index_plan.py` | Rows of (source rank, array, flat index) -> (target rank, array, flat index); every rank keeps its rows, one `alltoall` of counts and an `allgather` of peers; `execute(sources, targets)` is a gather, one `Alltoallv` (or `Neighbor_alltoallv` on a graph communicator shared with `migrate` when the rows go to a few peers or within `neighbours`), a scatter (`set` or `add`); `uses_neighbours` reports the path. |
| `migrate` | `points.py` | `migrate(destinations, *arrays, comm=, neighbours=)`: row i of every array goes to rank `destinations[i]`; raw buffers, one `Alltoallv` per array; received rows ordered by source rank. Already grouped destinations skip the stable sort and permutation copy (`_destination_order`). With `neighbours`: one `Allreduce` of flags (a row beyond the neighbours, a graph to build, an input error, creation generations), then `Neighbor_alltoall(v)` on a graph communicator cached per neighbour set on each communicator (alternating sets reuse their own graphs; a generation change on any rank rebuilds together). |
| `save`, `load`, `save_hdf5`, `load_hdf5` | `io.py` | `.npy` with every rank writing/reading its block through `MPI.File` subarray views; HDF5 parallel with MPI-enabled h5py, else gathered on rank 0. |
| `StencilOperator` | `sparse.py` | Offsets + coefficients (scalar or local-shape array per offset), optional per-row `overrides`; `apply(u)` (halo update + shifted sums), `to_petsc_mat()`, `+`, `-`, scalar `*`. |
| `dmda`, `petsc_numbering`, `copy_to_petsc`, `copy_from_petsc`, `from_petsc` | `petsc.py` | DMDA with the layout's axes reversed (PETSc x = last axis), cached per layout (`clear_dmda_cache`). |
| `to_xarray` | `xarray.py` | Gathers (to `root` or all) and wraps in a DataArray; coords as keyword args named after dims. |
| `default_comm`, `check_collective` | `_mpi.py` | `MPI.COMM_WORLD` of mpi4py or maybempi's stand-in; debug checks before every communication. |

## How it fits together

1. **Creation.** `mpa.zeros(shape, split=..., halo=..., periodic=...)` calls
   `creation._make_layout`, which builds a `Layout`. `Layout.__init__` picks the process
   grid (`_automatic_process_grid`, or `_fitting_grid` when an axis has fewer elements than
   ranks), the per-axis cuts (`chunk_bounds`, or explicit `bounds`), checks that every halo
   fits in the smallest block, optionally makes a Cartesian communicator (`reorder=True`),
   and computes this rank's `index_bounds` and `neighbours`. The creation function then
   allocates `storage_shape` with cunumpy (`xp.zeros`, ...) and wraps it in
   `DistributedArray(layout, storage)`.
2. **Elementwise work.** Operators and NumPy ufuncs go through `__array_ufunc__` ->
   `_elementwise`. Operands with the same layout (and scalars) are computed in one pass over
   the whole storage (`_elementwise_on_storage`), then halos are zeroed, unless inside
   `compute_halos`. In-place ops go through `_elementwise_into`. Other NumPy functions go
   through `__array_function__`, which looks them up in `_ARRAY_FUNCTIONS` at the bottom of
   `distributed_array.py`; anything not listed raises `TypeError` rather than gathering.
   Units, when set, are computed per operation by `_units.plan`.
3. **Halo exchange.** `update_halos` -> `_exchanged_axes` (axes this rank holds whole get
   their periodic halos copied locally) -> `_exchange` -> `_post_axis` (two receives and two
   sends per axis, tags offset by `_UPDATE_TAG`/`_ACCUMULATE_TAG`). Host C-ordered storage
   is sent in place with MPI subarray datatypes (`_subarray`, cached) and persistent
   requests kept per array (`_halo_plan`, `_HaloPlan`); device storage goes through
   contiguous buffers (`_buffer`) and host staging (`_staging`, `xp.mpi.MPIStaging`).
   `_arrive` writes or adds what arrived; `_fill_walls` applies `boundary=`. With
   `wait=False` and all axes, `_neighbourhood_exchange`/`_post_neighbourhood` send to every
   neighbour including diagonals at once (`_NEIGHBOUR_TAG`). `accumulate_halos` is the
   reverse: halo values are added to the neighbour's boundary cells, then cleared.
4. **Reductions.** Whole-array reductions reduce the local block, then `_allreduce` /
   `_allreduce_scalar` (MPI allreduce), so every rank gets the same host scalar. Reductions
   along an axis (`_reduce_along`, `_axis_result`, `_var_along`) and basic-index selections
   (`_select`, `_selection_plan`) send partial boxes through `_exchange.exchange_boxes` and
   stay distributed. Advanced indexing gathers first (`_gather_all`, then `_spread`).
5. **Moving data between layouts.** `redistribute(layout)` = `exchange_boxes` with each
   rank's block as its box; `rebalance(weights)` = `Layout.weighted` + `redistribute`.
   `CopyPlan` handles arrays on different communicators; `migrate` moves rows, not boxes.
6. **Output.** `gather`/`to_numpy` (Allgatherv/Gatherv), `io.save`/`load`, `to_xarray`.

**Compiled kernels.** None: mpiarray has no pyccel code and no cunumpy KernelPackage. All
local computation is NumPy/CuPy calls through `cunumpy` (`import cunumpy as xp`).

**MPI.** `_mpi.MPI` is `maybempi.get_mpi()`: mpi4py under a launcher, else a serial
stand-in with one rank. Every communicating call first calls `_mpi.check_collective(comm,
name)`, which also sets cunumpy's CUDA-awareness to False if the program has not declared it.

**GPU.** Storage is whatever cunumpy's backend gives (NumPy or CuPy). MPI buffers are wrapped
with `xp.mpi.mpi_buffer`, which stages device memory through the host unless
`xp.mpi.set_mpi_cuda_aware(True)` (or `mpi_is_cuda_aware(comm)`) was called.

## Where to look for ...

- How an axis is cut, or the process grid choice -> `layout.py`: `chunk_bounds`, `process_grid`, `_automatic_process_grid`, `_fitting_grid`, `Layout.__init__`.
- Load-balanced cuts -> `Layout.weighted` (`_balanced_cuts`, `_weight_profiles`) and `DistributedArray.rebalance`.
- Cell vs node arrays sharing a decomposition -> `Layout.aligned`.
- Which rank owns a cell / particle -> `Layout.owner`, `Layout.owners`.
- A new wall boundary condition for halos -> `_BOUNDARIES`, `_check_boundary`, `_fill_walls` in `distributed_array.py`.
- Halo exchange speed or message layout -> `_post_axis`, `_exchange`, `_halo_plan`, `_subarray`, `_post_neighbourhood`.
- Halo accumulation after particle deposits -> `accumulate_halos`, `_arrive` (accumulate branch).
- Adding a NumPy function -> `_ARRAY_FUNCTIONS` and the `_where`/`_clip`/`_concatenate`/... helpers at the end of `distributed_array.py`; a ufunc alias -> `ufuncs.py` and `__init__.py`.
- A new reduction or axis reduction -> `_global_reduction`, `_reduce_along`, `_axis_result`, `_finish`, and the public methods `sum` ... `std`.
- Global indexing and slicing -> `__getitem__`, `__setitem__`, `get`, `_normalize_basic_index`, `_select`, `_assign_basic`.
- A new creation function or layout keyword -> `creation.py` (`_make_layout`, `_layout_for`).
- Wrapping blocks a code already holds -> `creation.from_local`.
- Particle / row exchange -> `points.migrate`.
- Copies between patches or sub-communicators -> `copy.py` (`CopyPlan._plan`, `execute`).
- File formats -> `io.py`.
- PETSc solvers -> `petsc.py`, `Layout.dmda`, `StencilOperator.to_petsc_mat`; status in `PETSC.md`.
- Stencil operators -> `sparse.py`.
- Units -> `_units.py` (`plan`, `conversion_factor`), `DistributedArray.set_units`.
- Profiling regions -> `@sp.profile("mpiarray....", tags=PROFILE_TAGS)` decorators; the tag is in `_profiling.py`.
- Debugging hangs from collectives called on some ranks -> `_mpi.check_collective`, `MPIARRAY_DEBUG`.

## Tests, examples and docs

- `src/mpiarray/tests/unit/`: one `test_<topic>.py` per area (layout, layout bounds, random
  layouts, creation, from_local, distributed_array, numpy_functions, axis_reductions,
  distributed_results, boundary, neighbourhood, redistribute, migrate, copy, io, hdf5,
  xarray, units, sparse, petsc, profiling, debug, dependencies, examples, guides). The same
  tests run serially and under `mpiexec -n 2/3/4/6`; some need several ranks and skip
  otherwise. `make coverage` combines all runs (95% minimum; `petsc.py` is omitted since CI
  has no petsc4py).
- `_mpi_jobs.py` starts separate MPI jobs from a serial run: `test_examples.py` runs the
  first python block of `README.qmd` and `docs/src/content/docs/getting-started/quickstart.md`
  on 1 and 2 ranks; `test_guides.py` runs every notebook of `guides/` and
  `tutorials/` on 1, 2 and 4 ranks;
  `mpi_scripts/guide_claims.py` checks numbers quoted in the guides.
- `guides/*.ipynb` are the user guides (decomposition, halo exchange, layouts, particles,
  PETSc, sparse, GPU, units, xarray, heat equation, ...). `make docs-notebooks` executes and
  converts them into the Starlight site under `docs/`.
- CI: `.github/workflows/test_pytest.yml` (Python 3.10-3.13, with and without mpi4py),
  `static_analysis.yml`, `docs.yml`, `release.yml`; `.gitlab-ci.yml` runs the suite on GPUs
  with `CUNUMPY_BACKEND=cupy`, serially and on 2 and 4 ranks.
- No `examples/` folder; README.md is rendered from `README.qmd` (`make readme`).

## Conventions and gotchas

- Collective means every rank of `layout.comm` must call it in the same order: gathers,
  `__getitem__` with any index, reductions, halo updates, `redistribute`, `migrate`, I/O.
  Elementwise ops, `local` and `repr` do not communicate.
- `MPIARRAY_DEBUG=1` turns on the collective checks (`MPIARRAY_DEBUG_TIMEOUT`, default 30 s);
  it also makes `mpa.array` verify that all ranks passed the same data.
- Storage is C-ordered with `halo[axis]` cells on both sides of every axis, also along axes
  that are not split; `a.local` is `storage[layout.interior]`, a view.
- Results of elementwise ops have zero halo cells; in-place ops leave halos unchanged. Use
  `compute_halos()` only when halos hold neighbour values, not pending accumulations.
- `split=None` means every rank holds the whole array (`layout.replicated`); then
  `layout.distributed` is False and most operations are local. `allreduce_replicated` sums
  per-rank deposits into such arrays.
- Rank order is row-major on the process grid. PETSc gets the axes reversed (`petsc.py`).
- `reorder=True` replaces `layout.comm` with a Cartesian communicator; ranks in
  `neighbours`/`owner` refer to it.
- Starting a new halo exchange of an array before `wait()` on the previous one raises:
  persistent requests are shared per array.
- `numpy` functions not in `_ARRAY_FUNCTIONS` raise `TypeError`; call `gather()` first.
- Optional dependencies are imported lazily: mpi4py (else serial stand-in), h5py, xarray,
  astropy, petsc4py (no extra; install by hand, see `PETSC.md`).
- Profiling regions are off unless the application enables the `mpiarray` tag
  (`SCOPE_PROFILER_ENABLE_TAGS=mpiarray`).
- Tests inside a worktree or source tree rely on `pythonpath = ["src"]` in pyproject.
