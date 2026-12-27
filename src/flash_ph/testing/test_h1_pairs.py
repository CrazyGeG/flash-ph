"""Column reduction shared by Rips and Čech H1."""
import numpy as np
import pytest
import torch

from flash_ph._h1_pairs import cancel_pairs, killing_triangles, reduce_columns


def _reference(columns):
    """Plain set-based reduction, last column first."""
    reduced, pivots = {}, []
    for column in reversed(columns):
        column = set(column)
        while column and min(column) in reduced:
            column ^= reduced[min(column)]
        pivots.append(min(column) if column else -1)
        if column:
            reduced[min(column)] = column
    return pivots[::-1]


def _matrix(columns):
    offsets = np.r_[0, np.cumsum([len(c) for c in columns])].astype(np.int64)
    return offsets, np.concatenate(columns).astype(np.int32)


# Row counts on both sides of each level of marks.
@pytest.mark.parametrize("rows", [1, 63, 64, 65, 4096, 4097, 262_145, 600_000])
def test_pivots_match_set_reduction(rows):
    rng = np.random.default_rng(rows)
    for count, near in ((1, rows), (40, 5), (300, rows), (300, 70)):
        # Small ranges of rows force collisions and long chains of additions.
        near = min(near, rows)
        columns = []
        for _ in range(count):
            size = rng.integers(0, min(near, 12) + 1)
            low = rng.integers(0, rows - near + 1)
            columns.append(np.sort(low + rng.choice(near, size, replace=False)))
        assert reduce_columns(*_matrix(columns), rows).tolist() == _reference(columns)


@pytest.mark.parametrize("rows,length", [(4000, 1500), (4000, 20), (200_000, 1500),
                                         (200_000, 200)])
def test_long_columns(rows, length):
    """Reduced columns are stored as rows or as words, and outgrow both pools."""
    rng = np.random.default_rng(length)
    # Every column starts with row 0, so all but the last are reduced and stored.
    columns = [np.r_[0, 1 + np.sort(rng.choice(rows, size, replace=False))]
               for size in rng.integers(length // 2, length, 120)]
    # Later duplicates vanish, also in the middle of long columns.
    columns += columns[10:30]
    assert reduce_columns(*_matrix(columns), rows + 1).tolist() == _reference(columns)


def test_dense_random_matrix():
    rng = np.random.default_rng(1)
    columns = [np.flatnonzero(rng.random(300) < p) for p in rng.random(400) ** 2]
    pivots = reduce_columns(*_matrix(columns), 300)
    assert pivots.tolist() == _reference(columns)
    assert (pivots < 0).sum() >= 100


def test_cancel_pairs():
    entries = torch.tensor([5, 3, 5, 5, 1, 3, 9])
    assert cancel_pairs(entries).tolist() == [1, 5, 9]
    assert cancel_pairs(entries[:0]).tolist() == []


def test_killing_triangles():
    # Edges 0 to 5, births 2, 3 and 5. Edge 1 is no birth and must be ignored.
    births = torch.tensor([2, 3, 5])
    boundary = torch.tensor([t << 32 | e for t, e in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3)]])
    # Triangle 0 ends the younger class 3. Triangle 1 has the same boundary.
    assert killing_triangles(births, boundary, 6, 2).tolist() == [-1, 0, -1]
    assert killing_triangles(births, boundary[:0], 6, 0).tolist() == [-1, -1, -1]
    assert killing_triangles(births[:0], boundary, 6, 2).tolist() == []
