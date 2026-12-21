"""Distributed NumPy/CuPy arrays over MPI, with halo exchange.

```python
import mpiarray as mpa

a = mpa.array([1, 2, 3, 4])   # under mpiexec -n 2: [1, 2] on rank 0, [3, 4] on rank 1
b = mpa.zeros((64, 48), halo=1, periodic=(True, False))
total = (2 * a).sum()          # collective: the same value on every rank
```

The creation functions (`array`, `zeros`, `arange`, `fromfunction`, ...)
split the array along ``split`` (default: the first axis) over the ranks of
``comm`` (default: ``MPI.COMM_WORLD``). Without an MPI launcher, mpiarray runs
serially on maybempi's stand-in for mpi4py, as one rank holding everything.
Arrays come from cunumpy, so the same code runs on NumPy or CuPy. Device
buffers are passed straight to MPI when the MPI library reports CUDA support
(Open MPI ``MPIX_Query_cuda_support``, MPICH ``MPICH_GPU_SUPPORT_ENABLED``):
cunumpy detects it on the first device buffer; an unknown library, or
``xp.mpi.set_mpi_cuda_aware(False)``, stages them through the host.
"""

from importlib.metadata import PackageNotFoundError, version

import scope_profiler as sp

from mpiarray._mpi import default_comm
from mpiarray._profiling import PROFILE_TAGS
from mpiarray.copy import CopyPlan, copy_boxes
from mpiarray.creation import (
    arange,
    array,
    asarray,
    empty,
    empty_like,
    from_local,
    fromfunction,
    full,
    full_like,
    linspace,
    ones,
    ones_like,
    zeros,
    zeros_like,
)
from mpiarray.distributed_array import DistributedArray, HaloUpdate, compute_halos
from mpiarray.index_plan import IndexPlan
from mpiarray.io import load, load_hdf5, save, save_hdf5
from mpiarray.layout import Layout, block_numbering, chunk_bounds, process_grid

# petsc4py is imported only when a PETSc function is called
from mpiarray.petsc import copy_from_petsc, copy_to_petsc, from_petsc, petsc_numbering
from mpiarray.points import migrate
from mpiarray.redistribute import RedistributePlan
from mpiarray.sparse import StencilOperator
from mpiarray.ufuncs import (
    arccos,
    arccosh,
    arcsin,
    arcsinh,
    arctan,
    arctan2,
    arctanh,
    bitwise_and,
    bitwise_or,
    bitwise_xor,
    cbrt,
    ceil,
    conj,
    conjugate,
    copysign,
    cos,
    cosh,
    deg2rad,
    degrees,
    divmod,
    exp,
    exp2,
    expm1,
    float_power,
    floor,
    fmax,
    fmin,
    fmod,
    gcd,
    heaviside,
    hypot,
    invert,
    isfinite,
    isinf,
    isnan,
    lcm,
    left_shift,
    log,
    log1p,
    log2,
    log10,
    logaddexp,
    logaddexp2,
    logical_and,
    logical_not,
    logical_or,
    logical_xor,
    maximum,
    minimum,
    mod,
    nextafter,
    rad2deg,
    radians,
    reciprocal,
    remainder,
    right_shift,
    rint,
    sign,
    signbit,
    sin,
    sinh,
    spacing,
    sqrt,
    square,
    tan,
    tanh,
    trunc,
)

# xarray is imported only when a function here needs it
from mpiarray.xarray import to_xarray

# mpiarray's profiling regions (tagged "mpiarray") stay off unless the application
# enables the tag
sp.register_opt_in_tag(*PROFILE_TAGS)

try:
    __version__ = version("mpiarray")
except PackageNotFoundError:  # not installed, e.g. run from a source tree
    __version__ = "0.0.0+unknown"

__all__ = [
    "CopyPlan",
    "DistributedArray",
    "HaloUpdate",
    "IndexPlan",
    "Layout",
    "StencilOperator",
    "__version__",
    "arange",
    "arccos",
    "arccosh",
    "arcsin",
    "arcsinh",
    "arctan",
    "arctan2",
    "arctanh",
    "array",
    "asarray",
    "bitwise_and",
    "bitwise_or",
    "bitwise_xor",
    "block_numbering",
    "cbrt",
    "ceil",
    "chunk_bounds",
    "compute_halos",
    "conj",
    "conjugate",
    "copy_boxes",
    "copy_from_petsc",
    "copy_to_petsc",
    "copysign",
    "cos",
    "cosh",
    "default_comm",
    "deg2rad",
    "degrees",
    "divmod",
    "empty",
    "empty_like",
    "exp",
    "exp2",
    "expm1",
    "float_power",
    "floor",
    "fmax",
    "fmin",
    "fmod",
    "from_local",
    "from_petsc",
    "fromfunction",
    "full",
    "full_like",
    "gcd",
    "heaviside",
    "hypot",
    "invert",
    "isfinite",
    "isinf",
    "isnan",
    "lcm",
    "left_shift",
    "linspace",
    "load",
    "load_hdf5",
    "log",
    "log1p",
    "log2",
    "log10",
    "logaddexp",
    "logaddexp2",
    "logical_and",
    "logical_not",
    "logical_or",
    "logical_xor",
    "maximum",
    "migrate",
    "RedistributePlan",
    "minimum",
    "mod",
    "nextafter",
    "ones",
    "ones_like",
    "petsc_numbering",
    "process_grid",
    "rad2deg",
    "radians",
    "reciprocal",
    "remainder",
    "right_shift",
    "rint",
    "save",
    "save_hdf5",
    "sign",
    "signbit",
    "sin",
    "sinh",
    "spacing",
    "sqrt",
    "square",
    "tan",
    "tanh",
    "to_xarray",
    "trunc",
    "zeros",
    "zeros_like",
]
