"""Tests for IndexPlan: elements moved between flat arrays on the ranks, by index.

Run serially and under ``mpiexec -n N``: the rows are made from the ranks there are.
"""

from __future__ import annotations

import cunumpy as xp
import maybempi
import numpy as np
import pytest
from cunumpy import kernel_testing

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
    assert plan.uses_neighbours == (SIZE > 1)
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


@pytest.mark.parametrize("dtype", ["float64", "float32", "complex128", "int64"])
def test_added_rows_sum_into_shared_targets(dtype: str) -> None:
    """Every rank adds its element 1 into element 0 of every rank, twice."""

    def array(rank: int) -> np.ndarray:
        factor = 1.0 + 2.0j if np.dtype(dtype).kind == "c" else 1.0
        return (values(rank) * factor).astype(dtype)

    sources = np.repeat(np.arange(SIZE), 2 * SIZE)
    targets = np.tile(np.repeat(np.arange(SIZE), 2), SIZE)
    zeros = np.zeros_like(sources)
    plan = IndexPlan(sources, zeros, zeros + 1, targets, zeros, zeros, mode="add")
    data = xp.asarray(array(RANK))
    plan.execute([data], [data])
    expected = array(RANK)
    expected[0] += 2 * sum(array(r)[1] for r in range(SIZE))
    assert data.dtype == dtype
    np.testing.assert_allclose(xp.to_numpy(data), expected)


ADD_ON_CUPY = """
import cunumpy as xp
import numpy as np

from mpiarray import IndexPlan

assert xp.get_backend() == "cupy"
zeros = np.zeros(4, dtype=int)
plan = IndexPlan(zeros, zeros, np.arange(4), zeros, zeros, [2, 0, 2, 2], mode="add")
for dtype in ("float64", "float32", "complex128", "complex64", "int64", "int32"):
    factor = 1 + 2j if np.dtype(dtype).kind == "c" else 1
    source = (np.array([1, 2, 4, 8]) * factor).astype(dtype)
    target = xp.full(3, 100, dtype=dtype)
    with xp.profiling.count_transfers() as counter:
        plan.execute([xp.asarray(source)], [target])
    assert counter.to_host == 0
    expected = 100 + np.array([2, 0, 13]) * factor
    assert target.dtype == dtype
    np.testing.assert_array_equal(xp.to_numpy(target), expected)
"""


def test_added_rows_on_the_fake_cupy() -> None:
    kernel_testing.run_in_fake_cupy_subprocess(
        ADD_ON_CUPY, env={"CUNUMPY_BACKEND": "cupy"}, timeout=300
    )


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


def _paths(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """Record, per call of ``IndexPlan.execute``, whether it took the neighbour path."""
    from mpiarray import index_plan

    taken: list[bool] = []
    original = index_plan._exchange

    def recording(comm, graph, sendbuf, recvbuf, send_spec, receive_spec, *, neighbour):
        taken.append(neighbour)
        return original(
            comm,
            graph,
            sendbuf,
            recvbuf,
            send_spec,
            receive_spec,
            neighbour=neighbour,
        )

    monkeypatch.setattr(index_plan, "_exchange", recording)
    return taken


def test_ring_rows_use_neighbours_and_give_what_the_all_rank_path_gives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    taken = _paths(monkeypatch)
    plan = IndexPlan(*ring_rows())
    assert plan.uses_neighbours == (SIZE > 1)
    data = xp.asarray(values(RANK))
    plan.execute([data], [data])
    np.testing.assert_array_equal(xp.to_numpy(data), ring_expected(RANK))
    assert taken == ([True] if SIZE > 1 else [])
    # the same rows on the all-rank path give the same arrays
    all_rank = IndexPlan(*ring_rows(), neighbours=[])
    assert not all_rank.uses_neighbours
    other = xp.asarray(values(RANK))
    all_rank.execute([other], [other])
    np.testing.assert_array_equal(xp.to_numpy(other), ring_expected(RANK))
    assert taken == ([True, False] if SIZE > 1 else [])


@pytest.mark.skipif(SIZE < 3, reason="needs at least three ranks")
def test_a_plan_with_an_idle_rank_uses_neighbours(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # only rank 0 sends one row to rank 1: ranks 2 and up have no rows
    source = np.array([0], dtype=np.int64)
    target = np.array([1], dtype=np.int64)
    index = np.array([0], dtype=np.int64)
    mine = (source == RANK) | (target == RANK)
    taken = _paths(monkeypatch)
    plan = IndexPlan(
        source[mine],
        np.zeros(int(mine.sum()), dtype=np.int64),
        index[mine],
        target[mine],
        np.zeros(int(mine.sum()), dtype=np.int64),
        np.full(int(mine.sum()), 2, dtype=np.int64),
    )
    assert plan.uses_neighbours
    data = xp.asarray(values(RANK))
    plan.execute([data], [data])
    assert taken == [True]
    expected = values(RANK)
    if RANK == 1:
        expected[2] = values(0)[0]
    np.testing.assert_array_equal(xp.to_numpy(data), expected)


@pytest.mark.skipif(SIZE < 2, reason="needs two ranks")
def test_an_input_error_on_one_rank_raises_on_every_rank() -> None:
    rows = ring_rows()
    mine = (rows[0] == RANK) | (rows[3] == RANK)
    columns = [x[mine] for x in rows]
    if RANK == 0:  # an invalid destination on rank 0 only
        columns = [
            np.append(x, value)
            for x, value in zip(columns, (0, 0, 0, SIZE, 0, 0), strict=True)
        ]
    with pytest.raises(ValueError, match="outside the communicator"):
        IndexPlan(*columns)


@pytest.mark.skipif(SIZE < 2, reason="needs two ranks")
def test_all_to_all_takes_all_rank_path_when_not_few(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mpiarray import index_plan

    monkeypatch.setattr(index_plan, "_FEW_PEERS", 0)
    taken = _paths(monkeypatch)
    sources = np.repeat(np.arange(SIZE), SIZE)
    targets = np.tile(np.arange(SIZE), SIZE)
    zeros = np.zeros_like(sources)
    plan = IndexPlan(sources, zeros, zeros, targets, zeros, zeros, mode="add")
    assert not plan.uses_neighbours
    data = xp.asarray(values(RANK))
    plan.execute([data], [data])
    assert taken == [False]
    expected = values(RANK)
    expected[0] += sum(values(r)[0] for r in range(SIZE))
    np.testing.assert_allclose(xp.to_numpy(data), expected)


@pytest.mark.skipif(SIZE < 2, reason="needs two ranks")
def test_explicit_neighbours_are_used_and_a_far_row_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mpiarray import index_plan

    monkeypatch.setattr(index_plan, "_FEW_PEERS", 0)
    taken = _paths(monkeypatch)
    ring = [(RANK - 1) % SIZE, (RANK + 1) % SIZE]
    sources = np.repeat(np.arange(SIZE), SIZE)
    targets = np.tile(np.arange(SIZE), SIZE)
    zeros = np.zeros_like(sources)
    plan = IndexPlan(
        sources,
        zeros,
        zeros,
        targets,
        zeros,
        zeros,
        mode="add",
        neighbours=[r for r in range(SIZE) if r != RANK],
    )
    assert plan.uses_neighbours
    data = xp.asarray(values(RANK))
    plan.execute([data], [data])
    assert taken == [True]
    expected = values(RANK)
    expected[0] += sum(values(r)[0] for r in range(SIZE))
    np.testing.assert_allclose(xp.to_numpy(data), expected)

    if SIZE >= 4:
        # an extra row from rank 0 to rank 2, beyond rank 0's ring neighbours
        rows = tuple(
            np.append(column, value)
            for column, value in zip(ring_rows(), (0, 0, 0, 2, 0, 2), strict=True)
        )
        # rank 2 accepts rank 0, so only rank 0 goes beyond its neighbours
        allowed = ring + ([0] if RANK == 2 else [])
        far = IndexPlan(*rows, neighbours=allowed)
        assert not far.uses_neighbours
        data = xp.asarray(values(RANK))
        far.execute([data], [data])
        assert taken == [True, False]
        expected = ring_expected(RANK)
        if RANK == 2:
            expected[2] = values(0)[0]
        np.testing.assert_array_equal(xp.to_numpy(data), expected)


def test_bad_neighbours_raise_on_every_rank() -> None:
    with pytest.raises(ValueError, match="neighbours must be ranks"):
        IndexPlan(*ring_rows(), neighbours=[SIZE])


@pytest.mark.skipif(SIZE < 2, reason="needs two ranks")
@pytest.mark.parametrize("kind", ["length", "mode"])
def test_a_bad_constructor_input_on_one_rank_raises_on_every_rank(kind: str) -> None:
    rows = list(ring_rows())
    mode = "set"
    if kind == "length":
        if RANK == 0:
            rows[5] = rows[5][:-1]
        match = "target_index has"
    else:
        if RANK == 0:
            mode = "max"
        match = "mode must be one of"
    with pytest.raises(ValueError, match=match):
        IndexPlan(*rows, mode=mode)


@pytest.mark.skipif(SIZE < 2, reason="needs two ranks")
def test_a_non_contiguous_array_on_one_rank_raises_on_every_rank() -> None:
    plan = IndexPlan(*ring_rows())
    data = xp.zeros((N, 2)) if RANK == 0 else xp.asarray(values(RANK))
    array = data[:, 0] if RANK == 0 else data
    with pytest.raises(ValueError, match="not C-contiguous|another rank"):
        plan.execute([array], [array])


@pytest.mark.skipif(SIZE < 2, reason="needs two ranks")
def test_a_missing_source_array_on_one_rank_raises_on_every_rank() -> None:
    plan = IndexPlan(*ring_rows())
    data = xp.asarray(values(RANK))
    sources = [] if RANK == 0 else [data]
    with pytest.raises(ValueError, match="needs 1 source arrays|another rank"):
        plan.execute(sources, [data])


@pytest.mark.skipif(SIZE < 2, reason="needs two ranks")
def test_neighbours_must_be_given_on_every_rank_or_on_none() -> None:
    neighbours = [] if RANK == 0 else None
    with pytest.raises(
        ValueError, match="neighbours must be given on every rank or on none"
    ):
        IndexPlan(*ring_rows(), neighbours=neighbours)


@pytest.mark.parametrize("bad", [[1.9, 0.9], "10", [True, False], 3])
def test_non_integer_neighbours_are_refused(bad) -> None:
    with pytest.raises(ValueError, match="neighbours must be ranks"):
        IndexPlan(*ring_rows(), neighbours=bad)
