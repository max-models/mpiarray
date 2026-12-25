"""Device buffers reach the MPI calls directly when MPI is CUDA-aware.

The direct path needs a CUDA-aware MPI and a GPU together, so these tests run
on cunumpy's fake CuPy with small fake communicators that record whether the
buffers they receive are device arrays and check that nothing is staged
through the host. A real MPI run on the fake CuPy covers the host-staged path
in `test_distributed_array.py`.
"""

from __future__ import annotations

import cunumpy as xp

from mpiarray import _mpi


def test_check_collective_does_not_force_host_staging() -> None:
    recorded = xp.mpi.get_mpi_cuda_aware()
    try:
        xp.mpi.set_mpi_cuda_aware(None)
        _mpi.check_collective(_mpi.MPI.COMM_SELF, "test")
        assert xp.mpi.get_mpi_cuda_aware() is None
        xp.mpi.set_mpi_cuda_aware(True)
        _mpi.check_collective(_mpi.MPI.COMM_SELF, "test")
        assert xp.mpi.get_mpi_cuda_aware() is True
    finally:
        xp.mpi.set_mpi_cuda_aware(recorded)


DIRECT_SCRIPT = r"""
import numpy as np
import cunumpy as xp
from cunumpy import kernel_testing
import mpiarray as mpa
from mpiarray import _mpi as mpiarray_mpi

IN_PLACE = mpiarray_mpi.MPI.IN_PLACE

xp.mpi.set_mpi_cuda_aware(True)


def assert_device(arr, what):
    if not xp.is_gpu(arr):
        raise AssertionError(f"{what} is not a device array: {type(arr)}")


class Request:
    def Wait(self, status=None):
        pass

    Free = Wait
    Test = lambda self: True


class AllreduceComm:
    size, rank = 2, 0

    def __init__(self):
        self.buffers = []

    def Get_size(self):
        return self.size

    def Get_rank(self):
        return self.rank

    def allgather(self, value):
        return [value, value]

    def Allreduce(self, sendbuf, recvbuf=None, op=None):
        assert sendbuf is IN_PLACE
        assert_device(recvbuf, "Allreduce buffer")
        self.buffers.append(recvbuf)
        kernel_testing.host_buffer(recvbuf)[...] *= self.size


comm = AllreduceComm()
layout = mpa.Layout((3,), comm=comm, split=None)
a = mpa.DistributedArray(layout, xp.ones(3))
with xp.profiling.count_transfers() as counter:
    a.allreduce_replicated()
assert comm.buffers and counter.to_host == 0 and counter.to_device == 0
np.testing.assert_array_equal(xp.to_numpy(a.local_with_halos), 2.0)


class Graph:
    def __init__(self, comm):
        self.comm = comm

    def Neighbor_alltoall(self, send, receive):
        assert not xp.is_gpu(send) and not xp.is_gpu(receive)
        receive[...] = send

    def Neighbor_alltoallv(self, send_spec, receive_spec):
        sendbuf, _ = send_spec
        recvbuf, _ = receive_spec
        self.comm.record(sendbuf, "Neighbor_alltoallv send")
        self.comm.record(recvbuf, "Neighbor_alltoallv recv")

    def Free(self):
        pass


class Comm:
    size, rank = 2, 0

    def __init__(self, alltoall_receive=None, allgather_value=None):
        self.seen = []
        self.alltoall_receive = alltoall_receive
        self.allgather_value = allgather_value

    def Get_size(self):
        return self.size

    def Get_rank(self):
        return self.rank

    def record(self, buf, what):
        assert_device(buf, what)
        self.seen.append(what)

    def Allreduce(self, sendbuf, recvbuf=None, op=None):
        # flags of migrate/IndexPlan are host arrays, not payload buffers
        pass

    def alltoall(self, counts):
        return list(counts) if self.alltoall_receive is None else self.alltoall_receive

    def allgather(self, value):
        return [value, value] if self.allgather_value is None else self.allgather_value

    def Create_dist_graph_adjacent(self, sources, destinations, reorder=False):
        return Graph(self)

    def Alltoall(self, send, receive):
        receive[...] = 0

    def Alltoallv(self, send_spec, receive_spec):
        self.record(send_spec[0], "Alltoallv send")
        self.record(receive_spec[0], "Alltoallv recv")

    def Neighbor_alltoallv(self, send_spec, receive_spec):
        self.record(send_spec[0], "Neighbor_alltoallv send")
        self.record(receive_spec[0], "Neighbor_alltoallv recv")


# mpiarray.migrate, all-rank and neighbour paths
comm = Comm()
xs = xp.arange(4.0)
(migrated,) = mpa.migrate(xp.full(4, 1), xs, comm=comm)
assert comm.seen == ["Alltoallv send", "Alltoallv recv"]
assert xp.is_gpu(migrated) and migrated.shape == (0,)

comm = Comm()
(migrated,) = mpa.migrate(xp.zeros(4, dtype=int), xs, comm=comm, neighbours=[0])
assert comm.seen == [
    "Neighbor_alltoallv send",
    "Neighbor_alltoallv recv",
]

# IndexPlan.execute: one element from rank 0 to rank 1 and one back
comm = Comm()
rows = (np.array([0, 1]), np.zeros(2, dtype=int), np.zeros(2, dtype=int),
        np.array([1, 0]), np.zeros(2, dtype=int), np.zeros(2, dtype=int))
plan = mpa.IndexPlan(*rows, comm=comm, neighbours=[0, 1])
data = xp.zeros(2)
with xp.profiling.count_transfers() as counter:
    plan.execute([data], [data])
assert comm.seen == [
    "Neighbor_alltoallv send",
    "Neighbor_alltoallv recv",
]
assert counter.to_host == 0 and counter.to_device == 0


# halo update and accumulation on device storage
class HaloComm:
    size, rank = 2, 0

    def __init__(self):
        self.seen = []

    def Get_size(self):
        return self.size

    def Get_rank(self):
        return self.rank

    def record(self, buf, what):
        assert_device(buf, what)
        self.seen.append(what)

    def Irecv(self, buf, source=0, tag=0):
        self.record(buf, "Irecv")
        return Request()

    def Isend(self, buf, dest=0, tag=0):
        self.record(buf, "Isend")
        return Request()


comm = HaloComm()
layout = mpa.Layout((4,), comm=comm, split=0, halo=1, periodic=True)
stored = xp.arange(layout.storage_shape[0], dtype=float)
array = mpa.DistributedArray(layout, stored)
with xp.profiling.count_transfers() as counter:
    array.update_halos()
    array.accumulate_halos()
assert comm.seen and all(name in ("Irecv", "Isend") for name in comm.seen)
assert counter.to_host == 0 and counter.to_device == 0

# a rank with an empty halo / zero-length buffer still takes part
layout = mpa.Layout((4,), comm=comm, split=0, halo=0, periodic=True)
empty = mpa.DistributedArray(layout, xp.zeros(2))
empty.update_halos()
empty.accumulate_halos()

# a rank with no rows to send still enters the collective
comm = Comm()
(zero,) = mpa.migrate(xp.zeros(0, dtype=int), xp.zeros((0, 2)), comm=comm,
                      neighbours=[0])
assert zero.shape == (0, 2)
assert xp.is_gpu(zero)

print("DIRECT_OK")
"""


def test_device_buffers_go_directly_to_mpi_on_the_fake_cupy(monkeypatch) -> None:
    from cunumpy import kernel_testing

    kernel_testing.run_in_fake_cupy_subprocess(
        DIRECT_SCRIPT,
        env={"CUNUMPY_BACKEND": "cupy"},
        timeout=300,
    )
