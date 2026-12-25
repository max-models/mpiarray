---
title: Quickstart
description: Create a distributed array, run it on several ranks, and update its halo cells.
---

First, ensure that `mpiarray` is [installed](/mpiarray/getting-started/installation/).

## A distributed array

```python
import numpy as np

import mpiarray as mpa

a = mpa.array([1, 2, 3, 4])
print(a)  # this rank's block; printing never communicates

# a 64 x 48 grid split along x, one halo layer, periodic in x
rho = mpa.zeros((64, 48), halo=1, periodic=(True, False))
rank = rho.layout.rank
rho.local[...] = rank + 1.0  # write this rank's block
rho.update_halos()  # halo cells <- neighbours' boundary values

total = rho.sum()  # collective: the same value on every rank
full = rho.gather()  # collective: the whole array on every rank
sines = np.sin(a).gather()  # collective, so outside the `if`
if rank == 0:
    print(total, full.shape, sines)
```

Save it as `example.py` and run it on two ranks:

```bash
mpiexec -n 2 python example.py
```

Rank 0 prints its block `[1, 2]`, rank 1 prints `[3, 4]`. The same script also runs
serially (`python example.py`), as one rank holding the whole array: without an MPI
launcher mpiarray uses maybempi's stand-in for `mpi4py.MPI` and never starts MPI.

## What to remember

- Arrays are split along their first axis by default. Pass `split=(0, 1)` to split over
  two axes, or `split=None` to give every rank the whole array.
- Elementwise arithmetic and `a.local` never communicate. Reductions, `gather()`,
  `a[i, j]` and halo updates are **collective**: every rank must call them, also when only
  rank 0 needs the result.
- `update_halos()` copies the neighbours' boundary values into the halo cells, as needed
  before a stencil; `accumulate_halos()` adds the halo cells into the neighbours, as needed
  after depositing particles.

## Moving between layouts

`a.redistribute(layout)` moves an array to blocks cut another way, e.g. from blocks split
along x to pencils whole along x. When the same move repeats, as the transposes of a
distributed FFT do at every solve, a `RedistributePlan` finds what every rank sends once and
keeps its buffers:

```python
blocks = mpa.Layout((64, 48), split=0)
pencils = mpa.Layout((64, 48), split=1)
plan = mpa.RedistributePlan(blocks, pencils, dtype=complex)
back = plan.reverse()

block = np.ones(blocks.local_shape, dtype=complex)
pencil = plan.execute(block)  # collective: this rank's block of the pencils
block = back.execute(pencil)
```

## Moving rows to ranks

`mpa.migrate(destinations, *arrays)` sends row `i` of every array to rank `destinations[i]`,
as particles that left their block do. Pass `neighbours`, the ranks rows usually go to (a
decomposition's `adjacent_ranks`), and each rank exchanges with those ranks only; a call where
a row goes farther takes the all-rank path on every rank:

```python
from mpiarray.domain_decomposition import DomainDecomposition

comm = mpa.default_comm()
decomposition = DomainDecomposition(
    comm, decompose=[True, True], periodic=[True, False]
)
neighbours = decomposition.adjacent_ranks
rng = np.random.default_rng(rank)
positions = rng.uniform(0, 1, (100, 2))
owners = rng.choice([rank, *neighbours], 100)  # the rank each particle moves to
(positions,) = mpa.migrate(owners, positions, neighbours=neighbours)
```

On the CuPy backend the destination permutation and the gathered rows stay on the
device; only the per-rank counts are copied to the host for the MPI call, and the
device buffers go straight to MPI when it is CUDA-aware (`xp.mpi.mpi_is_cuda_aware`).
Destination and neighbour ranks must be integers; an input error on one rank raises
on every rank. The graph communicator of a neighbour set is cached on the communicator, so
alternating neighbour sets (a halo exchange and a particle move, say) reuse their graphs.

## Moving indexed elements

`mpa.IndexPlan` moves elements between flat arrays on the ranks by index. When every rank's
rows go to a few peers (the ranks a decomposition's `adjacent_ranks` gives), the plan keeps
a graph communicator and exchanges with `Neighbor_alltoallv`; a row beyond the neighbours
takes the all-rank path on every rank. `uses_neighbours` says which path the plan takes:

```python
comm = mpa.default_comm()
size, rank = comm.Get_size(), comm.Get_rank()
neighbours = [((rank - 1) % size), ((rank + 1) % size)] if size > 1 else []
ranks = np.arange(size)
zeros = np.zeros(size, dtype=int)
plan = mpa.IndexPlan(
    ranks,
    zeros,
    zeros,  # each rank's element 0
    (ranks + 1) % size,
    zeros,
    zeros,  # the next rank's element 0
    neighbours=neighbours,
)
assert plan.uses_neighbours == (size > 1)
values = np.array([float(rank)])
plan.execute([values], [values])  # collective
```

## GPU arrays

Select CuPy with `CUNUMPY_BACKEND=cupy` (or `xp.set_backend("cupy")`).
Device buffers go straight to MPI when the MPI library reports CUDA support
(Open MPI's `MPIX_Query_cuda_support` or MPICH's `MPICH_GPU_SUPPORT_ENABLED`),
detected on the first collective. An unknown library stages them through host
memory; set the answer yourself to override the detection:

```python
import cunumpy as xp
from maybempi import MPI  # mpi4py.MPI under mpiexec, a serial stand-in otherwise

xp.mpi.detect_mpi_cuda_aware()  # record the library's answer (unknown -> staged)
xp.mpi.set_mpi_cuda_aware(True)  # override: MPI takes device buffers
xp.mpi.mpi_is_cuda_aware(MPI.COMM_WORLD)  # collective probe with a tiny device exchange
```

## Profiling

mpiarray ships [scope-profiler](https://github.com/max-models/scope-profiler) regions for
its communication, reductions and I/O (`mpiarray.update_halos`, `mpiarray.gather`,
`mpiarray.redistribute`, `mpiarray.reduce`, `mpiarray.save`, ...). They are off by default
and cost well under a microsecond per call. A program that profiles itself with
scope-profiler records them once it enables the `mpiarray` tag:

```python
import scope_profiler as sp

sp.setup(enable_tags=["mpiarray"])  # or "*" for every library's regions
```

or, without changing the program, `SCOPE_PROFILER_ENABLE_TAGS=mpiarray` or
`scope-profiler run --enable-tag mpiarray script.py`.

## Next steps

- [Distributed arrays](/mpiarray/guides/distributed-arrays/): creating arrays, storage,
  halo cells and gathering.
- [Layouts](/mpiarray/guides/layouts/): how arrays are split and who neighbours whom.
- [Halo exchange](/mpiarray/guides/halo-exchange/): `update_halos` for stencils,
  `accumulate_halos` for deposition.
- [Operations and reductions](/mpiarray/guides/operations/): arithmetic, indexing,
  reductions, and which calls are collective.
- [GPU arrays](/mpiarray/guides/gpu/): CuPy and CUDA-aware MPI.
- The [API reference](/mpiarray/api/mpiarray/) for every class and function.
