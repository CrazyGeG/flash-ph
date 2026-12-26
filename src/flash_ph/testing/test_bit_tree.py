"""Bit-tree column reduction against a plain set-based reduction."""
import numpy as np
import pytest

from flash_ph import _bit_tree
from flash_ph._bit_tree import reduce_columns


def _reference(columns):
    reduced, pivots = {}, []
    for column in columns:
        column = set(column)
        while column and min(column) in reduced:
            column ^= reduced[min(column)]
        pivots.append(min(column) if column else -1)
        if column:
            reduced[min(column)] = column
    return pivots


def _random(rng, rows, count):
    columns = [np.sort(rng.choice(rows, rng.integers(0, min(rows, 12) + 1), replace=False))
               for _ in range(count)]
    offsets = np.r_[0, np.cumsum([len(c) for c in columns])].astype(np.int32)
    return columns, offsets, np.concatenate(columns).astype(np.int32)


# Row counts on both sides of each tree level.
@pytest.mark.parametrize("rows", [1, 63, 64, 65, 4096, 4097, 300_000])
def test_pivots_match_set_reduction(rows):
    rng = np.random.default_rng(rows)
    for count in (1, 40, 200):
        columns, offsets, entries = _random(rng, rows, count)
        owner = np.full(rows, -1, np.int32)
        # Preassign one unreduced column by its pivot, as for apparent pairs.
        known = next((c for c in range(count) if len(columns[c])), None)
        order = [c for c in range(count) if c != known]
        if known is not None:
            owner[columns[known][0]] = known
        pivots, status = reduce_columns(
            np.array(order, np.int64), offsets, entries, owner, 2**62, 10**6)
        first = [] if known is None else [columns[known]]
        assert status == 0
        assert pivots.tolist() == _reference(first + [columns[c] for c in order])[len(first):]


def test_many_columns_are_reduced_in_parallel(monkeypatch):
    """Collisions within and between the parts that run on separate threads."""
    monkeypatch.setattr(_bit_tree, "_PARALLEL_COLUMNS", 1)
    monkeypatch.setattr(_bit_tree, "get_num_threads", lambda: 3)
    rng = np.random.default_rng(0)
    for count, rows in ((5, 9), (400, 120), (600, 5000)):
        columns, offsets, entries = _random(rng, rows, count)
        owner, known = np.full(rows, -1, np.int32), []
        # Unreduced owners must have distinct pivots.
        for c in range(0, count, 3):
            if len(columns[c]) and owner[columns[c][0]] < 0:
                owner[columns[c][0]] = c
                known.append(c)
        order = np.setdiff1d(np.arange(count), known)
        pivots, status = reduce_columns(order, offsets, entries, owner, 2**62, 10**7)
        expected = _reference([columns[c] for c in known] + [columns[c] for c in order])
        assert status == 0 and pivots.tolist() == expected[len(known):]


def test_limits_are_reported():
    offsets, entries = np.array([0, 2, 4], np.int32), np.array([0, 1, 0, 2], np.int32)
    order = np.arange(2)

    def run(work, pool):
        return reduce_columns(order, offsets, entries, np.full(3, -1, np.int32), work, pool)

    assert run(2, 4)[1] == 0
    assert run(1, 4)[1] == 1
    assert run(2, 3)[1] == 2

    # A column that did not fit in the pool must not look reduced.
    owner = np.full(3, -1, np.int32)
    pivots, status = reduce_columns(order, offsets, entries, owner, 2, 0)
    assert status == 2 and (pivots == -1).all() and (owner == -1).all()
