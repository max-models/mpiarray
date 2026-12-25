"""Run `mpa.migrate` on cunumpy's fake CuPy under two MPI ranks.

The rows are packed, sent and received on the device; only the per-rank counts
may go to the host. Prints ``DEVICE_MIGRATE_OK`` on rank 0.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import cunumpy as xp
import numpy as np
from maybempi import get_mpi

import mpiarray as mpa

MPI = get_mpi()
comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()
xp.mpi.set_mpi_cuda_aware(True)


def check_transfers(transfers, label):
    bad = [
        e
        for e in transfers.events
        if e.kind in ("to_host", "to_device") and (e.nbytes or 0) > 8 * size
    ]
    assert not bad, f"{label}: large transfers: {[str(e) for e in bad]}"
    assert transfers.to_device == 0, f"{label}: {transfers.report()}"
    assert transfers.to_host >= 1, f"{label}: no counts went to the host"


def expected(ids, destinations):
    sent = comm.allgather((ids, destinations))
    return np.concatenate([i[d == rank] for i, d in sent])


def main() -> None:
    rng = np.random.default_rng(11 + rank)
    count = 40 + 7 * rank
    ids = rank * 1000 + np.arange(count, dtype=np.int64)
    destinations = rng.integers(0, size, count)
    positions = np.stack([ids, 2 * ids], axis=1).astype(float)
    peers = [(rank - 1) % size, (rank + 1) % size]
    for label, use_neighbours in (("neighbours", True), ("all-rank", False)):
        with xp.profiling.count_transfers() as transfers:
            got_ids, got_positions = mpa.migrate(
                xp.asarray(destinations),
                xp.asarray(ids),
                xp.asarray(positions),
                neighbours=peers if use_neighbours else None,
            )
        check_transfers(transfers, label)
        want = expected(ids, destinations)
        np.testing.assert_array_equal(xp.to_numpy(got_ids), want)
        np.testing.assert_array_equal(
            xp.to_numpy(got_positions), np.stack([want, 2 * want], 1)
        )

    # an input error on one rank still raises on every rank, also on the device
    bad_destinations = np.full(2, (rank + 1) % size, dtype=np.int64)
    if rank == 0:
        bad_destinations[0] = size
    try:
        mpa.migrate(
            xp.asarray(bad_destinations), xp.asarray(np.zeros(2)), neighbours=peers
        )
    except ValueError:
        pass
    else:
        raise AssertionError("an out-of-range destination was accepted")

    # wrong-kind index arrays are refused, not cast to int64
    for values in (np.array([True, False]), np.array([0.0, 1.0])):
        try:
            mpa.migrate(xp.asarray(values), xp.asarray(np.zeros(2)), neighbours=peers)
        except ValueError:
            pass
        else:
            raise AssertionError(f"a {values.dtype} destination was accepted")

    if rank == 0:
        print("DEVICE_MIGRATE_OK", flush=True)


if __name__ == "__main__":
    main()
