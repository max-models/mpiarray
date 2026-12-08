"""Tests for IndexPlan: elements moved between flat arrays on the ranks, by index.

Run serially and under ``mpiexec -n N``: the rows are made from the ranks there are.
"""

from __future__ import annotations

import cunumpy as xp
import maybempi
import numpy as np
import pytest

from mpiarray import IndexPlan

MPI = maybempi.get_mpi()
WORLD = MPI.COMM_WORLD
SIZE = WORLD.Get_size()
RANK = WORLD.Get_rank()

N = 6  # elements of every rank's array


def values(rank: int) -> np.ndarray:
    """The array of ``rank`` before a plan runs: distinct values."""
    return 100.0 * rank + np.arange(N, dtype=float)


def ring_rows() -> tuple[np.ndarray, ...]:
    """Every rank's elements 0..3 into the next rank's elements 2..5, reversed."""
    ranks = np.repeat(np.arange(SIZE), 4)
    index = np.tile(np.arange(4), SIZE)
    return (
        ranks,
        np.zeros_like(ranks),
        index,
        (ranks + 1) % SIZE,
        np.zeros_like(ranks),
        5 - index,
    )


def ring_expected(rank: int) -> np.ndarray:
    """The array of ``rank`` after the ring plan."""
    expected = values(rank)
    previous = values((rank - 1) % SIZE)
    expected[5 - np.arange(4)] = previous[:4]
    return expected


def test_elements_go_around_the_ring_with_all_rows_on_every_rank() -> None:
    plan = IndexPlan(*ring_rows())
    data = xp.asarray(values(RANK))
    plan.execute([data], [data])
    np.testing.assert_array_equal(xp.to_numpy(data), ring_expected(RANK))
    assert plan.num_sent + plan.num_local == 4
    assert plan.num_received + plan.num_local == 4
    assert plan.num_local == (4 if SIZE == 1 else 0)
    plan.execute([data], [data])  # again: the plan is kept
    assert "IndexPlan(mode='set'" in repr(plan)


def test_each_rank_may_pass_only_its_own_rows() -> None:
    rows = ring_rows()
    mine = (rows[0] == RANK) | (rows[3] == RANK)
    plan = IndexPlan(*(column[mine] for column in rows))
    data = xp.asarray(values(RANK))
    plan.execute([data], [data])
    np.testing.assert_array_equal(xp.to_numpy(data), ring_expected(RANK))


def test_every_source_is_read_before_a_target_is_written() -> None:
    """Two elements of one array swapped, and a copy into another array of the same rank."""
    rank = np.full(3, RANK) if SIZE == 1 else np.repeat(np.arange(SIZE), 3)
    k = rank.size // 3
    plan = IndexPlan(
        rank,
        np.tile([0, 0, 0], k),
        np.tile([0, 1, 2], k),
        rank,
        np.tile([0, 0, 1], k),
        np.tile([1, 0, 4], k),
    )
    data, other = xp.asarray(values(RANK)), xp.zeros((2, 3))
    plan.execute([data], [data, other])
    expected = values(RANK)
    expected[[0, 1]] = expected[[1, 0]]
    np.testing.assert_array_equal(xp.to_numpy(data), expected)
    assert xp.to_numpy(other)[1, 1] == values(RANK)[2]  # flat index 4 of a 2x3 array
    assert plan.num_local == 3


def test_added_rows_sum_into_shared_targets() -> None:
    """Every rank adds its element 1 into element 0 of every rank, twice."""
    sources = np.repeat(np.arange(SIZE), 2 * SIZE)
    targets = np.tile(np.repeat(np.arange(SIZE), 2), SIZE)
    zeros = np.zeros_like(sources)
    plan = IndexPlan(sources, zeros, zeros + 1, targets, zeros, zeros, mode="add")
    data = xp.asarray(values(RANK))
    plan.execute([data], [data])
    expected = values(RANK)
    expected[0] += 2 * sum(values(r)[1] for r in range(SIZE))
    np.testing.assert_allclose(xp.to_numpy(data), expected)


def test_an_empty_plan_does_nothing() -> None:
    empty = np.zeros(0, dtype=np.int64)
    plan = IndexPlan(empty, empty, empty, empty, empty, empty)
    data = xp.asarray(values(RANK))
    plan.execute([data], [data])
    np.testing.assert_array_equal(xp.to_numpy(data), values(RANK))
    assert plan.num_sent == plan.num_received == plan.num_local == 0


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({3: SIZE}, "outside the communicator"),
        ({0: -1}, "outside the communicator"),
        ({2: -1}, "must not be negative"),
    ],
)
def test_bad_rows_raise_on_every_rank(change: dict, message: str) -> None:
    rows = list(ring_rows())
    for column, value in change.items():
        rows[column] = rows[column].copy()
        rows[column][0] = value
    with pytest.raises(ValueError, match=message):
        IndexPlan(*rows)


def test_columns_of_different_lengths_and_unknown_modes_are_refused() -> None:
    rows = list(ring_rows())
    with pytest.raises(ValueError, match="unknown|mode must be"):
        IndexPlan(*rows, mode="max")
    rows[5] = rows[5][:-1]
    with pytest.raises(ValueError, match="target_index has"):
        IndexPlan(*rows)


def test_strided_arrays_are_refused() -> None:
    plan = IndexPlan(*ring_rows())
    data = xp.zeros((N, 2))
    with pytest.raises(ValueError, match="not C-contiguous"):
        plan.execute([data[:, 0]], [data[:, 0]])


@pytest.mark.skipif(SIZE < 2, reason="needs two ranks")
def test_ranks_that_disagree_on_their_rows_are_refused() -> None:
    rows = ring_rows()
    if RANK == 0:  # one more element to rank 1, which rank 1 does not expect
        rows = tuple(np.append(column, column[0]) for column in rows)
    with pytest.raises(ValueError, match="disagree"):
        IndexPlan(*rows)
