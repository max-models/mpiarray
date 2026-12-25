"""Tests for mpa.migrate: rows of arrays sent to destination ranks."""

from __future__ import annotations

import cunumpy as xp
import numpy as np
import pytest

import mpiarray as mpa
from mpiarray.tests.unit._mpi_jobs import SERIAL_RUN, run_job

comm = mpa.default_comm()
rank, size = comm.Get_rank(), comm.Get_size()


def test_rows_reach_their_destinations_in_order() -> None:
    rng = np.random.default_rng(rank)
    count = 20 + 3 * rank
    ids = rank * 1000 + np.arange(count)
    destinations = rng.integers(0, size, count)
    positions = np.stack([ids, -ids], axis=1).astype(float)
    flags = (ids % 2).astype(np.int8)
    got_ids, got_positions, got_flags = mpa.migrate(destinations, ids, positions, flags)
    sent = comm.allgather((ids, destinations))
    expected = np.concatenate([i[d == rank] for i, d in sent])
    np.testing.assert_array_equal(xp.to_numpy(got_ids), expected)
    np.testing.assert_array_equal(
        xp.to_numpy(got_positions), np.stack([expected, -expected], 1)
    )
    np.testing.assert_array_equal(xp.to_numpy(got_flags), expected % 2)


def test_owners_then_migrate() -> None:
    layout = mpa.Layout((4 * size, 3))
    cells = np.column_stack([np.arange(4 * size), np.zeros(4 * size, dtype=int)])
    (moved,) = mpa.migrate(layout.owners(cells), cells)
    assert (layout.owners(xp.to_numpy(moved)) == rank).all()
    assert len(moved) == 4 * size  # every rank sent its 4 cells to this one


def test_empty_and_bad_inputs() -> None:
    (empty,) = mpa.migrate(np.zeros(0, dtype=int), np.zeros((0, 2)))
    assert empty.shape == (0, 2)
    with pytest.raises(ValueError, match="between 0 and"):
        mpa.migrate(np.array([size]), np.zeros(1))
    with pytest.raises(ValueError, match="one row per destination"):
        mpa.migrate(np.zeros(2, dtype=int), np.zeros(3))
    with pytest.raises(ValueError, match="1-D array of ranks"):
        mpa.migrate(np.zeros((2, 1), dtype=int), np.zeros(2))
    with pytest.raises(ValueError, match="integers"):
        mpa.migrate(np.array([True, False]), np.zeros(2))
    with pytest.raises(ValueError, match="integers"):
        mpa.migrate(np.array([0.0, 1.0]), np.zeros(2))
    with pytest.raises(ValueError, match="neighbours must be integers"):
        mpa.migrate(np.zeros(0, dtype=int), np.zeros(0), neighbours=[1.0])


def test_destination_order_is_none_when_rows_are_sorted():
    from mpiarray import points

    host = np.array([0, 0, 1, 1, 2])
    assert points._destination_order(host) is None
    assert points._destination_order(host[:1]) is None
    unsorted = np.array([2, 0, 1, 0])
    order = points._destination_order(unsorted)
    assert order is not None and order.tolist() == [1, 3, 2, 0]


def _ring(rank_: int) -> list[int]:
    """The two neighbours of a rank on a periodic ring of all ranks."""
    return [(rank_ - 1) % size, (rank_ + 1) % size]


def _expected(ids: np.ndarray, destinations: np.ndarray) -> np.ndarray:
    sent = comm.allgather((ids, destinations))
    return np.concatenate([i[d == rank] for i, d in sent])


def _paths(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """Record, per call of ``migrate``, whether it took the neighbour path."""
    from mpiarray import points

    taken: list[bool] = []
    original = points._exchange

    def recording(*args, neighbour):
        taken.append(neighbour)
        return original(*args, neighbour=neighbour)

    monkeypatch.setattr(points, "_exchange", recording)
    return taken


def test_neighbour_rows_equal_the_all_rank_path(monkeypatch) -> None:
    taken = _paths(monkeypatch)
    rng = np.random.default_rng(7 + rank)
    count = 30 + 5 * rank
    ids = rank * 1000 + np.arange(count)
    destinations = np.array(_ring(rank) + [rank])[rng.integers(0, 3, count)]
    positions = np.stack([ids, 2 * ids], axis=1).astype(float)
    got_ids, got_positions = mpa.migrate(
        destinations, ids, positions, neighbours=_ring(rank)
    )
    all_ids, all_positions = mpa.migrate(destinations, ids, positions)
    assert taken == ([True, False] if size > 1 else [])
    expected = _expected(ids, destinations)
    np.testing.assert_array_equal(xp.to_numpy(got_ids), expected)
    np.testing.assert_array_equal(xp.to_numpy(got_ids), xp.to_numpy(all_ids))
    np.testing.assert_array_equal(
        xp.to_numpy(got_positions), xp.to_numpy(all_positions)
    )


def test_a_row_beyond_the_neighbours_takes_the_all_rank_path(monkeypatch) -> None:
    # rank 0 sends one row two ranks away, not a neighbour on a ring of 5 or more
    # ranks: every rank then falls back to the all-rank path and gets the same rows
    if size < 5:
        pytest.skip("on fewer than five ranks every rank is a ring neighbour")
    taken = _paths(monkeypatch)
    ids = rank * 100 + np.arange(4)
    destinations = np.full(4, (rank + 1) % size)
    if rank == 0:
        destinations[0] = 2
    (got,) = mpa.migrate(destinations, ids, neighbours=_ring(rank))
    assert taken == [False]
    np.testing.assert_array_equal(xp.to_numpy(got), _expected(ids, destinations))


def test_neighbours_with_nothing_to_send() -> None:
    (got,) = mpa.migrate(
        np.zeros(0, dtype=int), np.zeros((0, 3)), neighbours=_ring(rank)
    )
    assert got.shape[0] == 0


def test_bad_neighbours() -> None:
    with pytest.raises(ValueError, match="neighbours must be ranks"):
        mpa.migrate(np.zeros(0, dtype=int), np.zeros(0), neighbours=[size])


@pytest.mark.parametrize("use_neighbours", [False, True])
@pytest.mark.parametrize(
    "bad",
    [
        ("neighbours", "neighbours must be ranks"),
        ("destinations", "destinations must be ranks"),
        ("rows", "one row per destination"),
    ],
)
def test_an_input_error_on_one_rank_raises_on_every_rank(
    bad: tuple[str, str], use_neighbours: bool
) -> None:
    # the ranks share an error flag (in the call's one reduction with neighbours,
    # in the negative counts without), so the ranks without the error raise too
    if size == 1:
        pytest.skip("needs a second rank")
    if bad[0] == "neighbours" and not use_neighbours:
        pytest.skip("neighbours only")
    kind, message = bad
    neighbours = _ring(rank) if use_neighbours else None
    destinations = np.full(2, (rank + 1) % size)
    values = np.zeros(2)
    if rank == 0:
        if kind == "neighbours":
            neighbours = [*_ring(rank), size]
        elif kind == "destinations":
            destinations = np.array([size, 0])
        elif kind == "rows":
            values = np.zeros(3)
    match = message if rank == 0 else "an input error on another rank"
    with pytest.raises(ValueError, match=match):
        mpa.migrate(destinations, values, neighbours=neighbours)
    (got,) = mpa.migrate(destinations[:0], values[:0], neighbours=_ring(rank))
    assert got.shape == (0,)  # the ranks still agree after the error


def test_neighbours_that_change_on_some_ranks_only() -> None:
    # a ring, then the ring with an extra edge 0 - 2: only ranks 0 and 2 get new
    # neighbours, the others reuse their graph; no rank may hang
    ids = rank * 10 + np.arange(3)
    destinations = np.full(3, (rank + 1) % size)
    for extra in (False, True):
        neighbours = _ring(rank)
        if extra and rank in (0, 2 % size):
            neighbours.append(2 % size if rank == 0 else 0)
        (got,) = mpa.migrate(destinations, ids, neighbours=neighbours)
        np.testing.assert_array_equal(xp.to_numpy(got), _expected(ids, destinations))


def test_neighbours_that_change_back_and_forth_on_some_ranks() -> None:
    # all ranks neighbours, then a chain where only the end ranks lose neighbours,
    # then all again: a rank whose neighbours never change must still use the graph
    # its partners use (the case of picnic's cases on 3 ranks)
    if size < 3:
        pytest.skip("needs three ranks")
    everyone = [r for r in range(size) if r != rank]
    chain = [r for r in (rank - 1, rank + 1) if 0 <= r < size]
    ids = rank * 10 + np.arange(2)
    for neighbours in (everyone, chain, everyone, chain):
        destinations = np.array([chain[0]] * 2)
        (got,) = mpa.migrate(destinations, ids, neighbours=neighbours)
        np.testing.assert_array_equal(xp.to_numpy(got), _expected(ids, destinations))


@pytest.mark.skipif(not SERIAL_RUN, reason="starts its own 2-rank MPI job")
def test_device_migrate_stays_on_the_device() -> None:
    """On cunumpy's fake CuPy, rows stay on the device; only the counts cross."""
    from pathlib import Path

    job = Path(__file__).with_name("_device_migrate_job.py")
    output = run_job(
        2,
        [str(job)],
        env={"CUNUMPY_BACKEND": "cupy", "CUNUMPY_FAKE_CUPY": "1"},
    )
    assert "DEVICE_MIGRATE_OK" in output, output


def test_graphs_of_several_neighbour_sets_are_kept(monkeypatch) -> None:
    """Alternating two neighbour sets creates each graph once, not every call."""
    if size < 2:
        pytest.skip("needs a second rank")
    from mpiarray import points

    duplicate = comm.Dup()
    calls: list[tuple[int, ...]] = []
    original = points._create_neighbour_graph

    def recording(comm_: object, neighbours: tuple[int, ...]) -> object:
        calls.append(neighbours)
        return original(comm_, neighbours)

    monkeypatch.setattr(points, "_create_neighbour_graph", recording)
    ids = np.arange(3)
    destinations = np.full(3, rank)
    for neighbours in ((rank,), tuple(range(size)), (rank,), tuple(range(size))):
        (got,) = mpa.migrate(
            destinations, ids, comm=duplicate, neighbours=list(neighbours)
        )
        np.testing.assert_array_equal(xp.to_numpy(got), ids)
    assert len(calls) == 2
