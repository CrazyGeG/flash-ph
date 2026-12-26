"""Sparse F2 column reduction with a bit-tree working column.

The working column is a bit set under a 64-ary tree of occupancy words.
Adding a column flips one bit per entry and usually touches one or two words.
Finding the pivot reads one word per level, so long columns are never
merged or copied while they are being reduced.

Unreduced columns never change, so each column can add them on its own until
its pivot belongs to a reduced column. This first step runs in parallel, but it
is the smaller part of the work. The rest follows in order on one thread.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import get_num_threads, njit

_PARALLEL_COLUMNS = 2048
_MAX_THREADS = 16


@njit(cache=True, nogil=True)
def _first_bit(word):
    pos = 0
    for shift in (32, 16, 8, 4, 2, 1):
        if not word & ((np.uint64(1) << np.uint64(shift)) - np.uint64(1)):
            word >>= np.uint64(shift)
            pos += shift
    return pos


@njit(cache=True, nogil=True)
def _flip(tree, base, levels, i):
    for level in range(levels):
        w = base[level] + (i >> 6)
        old = tree[w]
        new = old ^ (np.uint64(1) << np.uint64(i & 63))
        tree[w] = new
        if old != 0 and new != 0:
            return
        i >>= 6


@njit(cache=True, nogil=True)
def _first(tree, base, levels):
    if tree[base[levels - 1]] == 0:
        return -1
    i = 0
    for level in range(levels - 1, -1, -1):
        i = (i << 6) | _first_bit(tree[base[level] + i])
    return i


@njit(cache=True, nogil=True)
def _empty_tree(rows):
    sizes = []
    size = rows
    while True:
        size = max(1, (size + 63) >> 6)
        sizes.append(size)
        if size == 1:
            break
    base = np.zeros(len(sizes) + 1, np.int64)
    for level in range(len(sizes)):
        base[level + 1] = base[level] + sizes[level]
    return np.zeros(base[-1], np.uint64), base, len(sizes)


@njit(cache=True, nogil=True)
def _store(tree, base, levels, pool, top, max_pool):
    """Move the working column to the end of the pool. Return (pool, top), top < 0 if full."""
    row = _first(tree, base, levels)
    while row >= 0:
        if top == len(pool):
            if top >= max_pool:
                return pool, -1
            grown = np.empty(min(max_pool, max(1 << 10, 2 * top)), np.int32)
            grown[:top] = pool
            pool = grown
        pool[top] = row
        top += 1
        _flip(tree, base, levels, row)
        row = _first(tree, base, levels)
    return pool, top


@njit(cache=True, nogil=True)
def _add_unreduced(columns, offsets, rows, owner, max_work, max_pool):
    """Reduce each column by the unreduced ones only. ``owner`` is not changed.

    Returns the column ends in the pool, the pool, the work and a status.
    """
    tree, base, levels = _empty_tree(len(owner))
    pool = np.empty(min(max_pool, 1 << 16), np.int32)
    ends = np.zeros(len(columns), np.int64)
    top = 0
    work = 0
    for c in range(len(columns)):
        for k in range(offsets[columns[c]], offsets[columns[c] + 1]):
            _flip(tree, base, levels, np.int64(rows[k]))
        while True:
            pivot = _first(tree, base, levels)
            if pivot < 0 or owner[pivot] < 0:
                break
            begin, end = np.int64(offsets[owner[pivot]]), np.int64(offsets[owner[pivot] + 1])
            for k in range(begin, end):
                _flip(tree, base, levels, np.int64(rows[k]))
            work += end - begin
            if work > max_work:
                return ends, pool, work, 1
        pool, top = _store(tree, base, levels, pool, top, max_pool)
        if top < 0:
            return ends, pool, work, 2
        ends[c] = top
    return ends, pool[:top], work, 0


@njit(cache=True, nogil=True)
def _finish(ptr, pool, offsets, rows, owner, work, max_work, max_pool):
    """Reduce the stored columns in order. Return the pivots and a status."""
    tree, base, levels = _empty_tree(len(owner))
    count = len(ptr) - 1
    start, stop = ptr[:-1].copy(), ptr[1:].copy()
    pivots = np.full(count, -1, np.int64)
    top = len(pool)
    for c in range(count):
        if start[c] == stop[c]:
            continue
        pivot = np.int64(pool[start[c]])
        if owner[pivot] != -1:
            for k in range(start[c], stop[c]):
                _flip(tree, base, levels, np.int64(pool[k]))
            while pivot >= 0 and owner[pivot] != -1:
                other = owner[pivot]
                if other >= 0:
                    begin, end = np.int64(offsets[other]), np.int64(offsets[other + 1])
                    for k in range(begin, end):
                        _flip(tree, base, levels, np.int64(rows[k]))
                else:
                    # Reduced columns are encoded as -2 - c.
                    begin, end = start[-2 - other], stop[-2 - other]
                    for k in range(begin, end):
                        _flip(tree, base, levels, np.int64(pool[k]))
                work += end - begin
                if work > max_work:
                    return pivots, 1
                pivot = _first(tree, base, levels)
            # Reuse the old place if the new column fits.
            k = start[c]
            while pivot >= 0 and k < stop[c]:
                pool[k] = pivot
                _flip(tree, base, levels, pivot)
                pivot = _first(tree, base, levels)
                k += 1
            if pivot >= 0:
                for k in range(start[c], stop[c]):
                    _flip(tree, base, levels, np.int64(pool[k]))
                start[c] = top
                pool, top = _store(tree, base, levels, pool, top, max_pool)
                if top < 0:
                    return pivots, 2
                stop[c] = top
            else:
                stop[c] = k
            if start[c] == stop[c]:
                continue
            pivot = np.int64(pool[start[c]])
        owner[pivot] = -2 - c
        pivots[c] = pivot
    return pivots, 0


def reduce_columns(columns, offsets, rows, owner, max_work, max_pool):
    """Reduce ``columns`` in order, with the smallest row as pivot.

    Column c has entries ``rows[offsets[c]:offsets[c + 1]]``. ``owner[r]``
    names an unreduced column whose pivot is already row r, or is -1. It is
    updated in place.

    Returns the pivot row per reduced column (-1 if it vanished) and a status:
    0 when complete, 1 after ``max_work`` added entries, 2 if the columns need
    more than ``max_pool`` stored entries. After status 1 or 2 the remaining
    columns are unreduced and also read -1.
    """
    threads = min(get_num_threads(), _MAX_THREADS) if len(columns) >= _PARALLEL_COLUMNS else 1

    def first(part):
        return _add_unreduced(part, offsets, rows, owner, max_work, max_pool)

    if threads == 1:
        parts = [first(columns)]
    else:
        with ThreadPoolExecutor(threads) as workers:
            parts = list(workers.map(first, np.array_split(columns, 8 * threads)))
    work = sum(part[2] for part in parts)
    stored = sum(len(part[1]) for part in parts)
    status = max(part[3] for part in parts)
    if not status:
        status = 1 if work > max_work else 2 if stored > max_pool else 0
    if status:
        return np.full(len(columns), -1, np.int64), status
    ptr = np.zeros(len(columns) + 1, np.int64)
    at = shift = 0
    for ends, pool, _, _ in parts:
        ptr[at + 1:at + 1 + len(ends)] = ends + shift
        at += len(ends)
        shift += len(pool)
    pool = np.concatenate([part[1] for part in parts])
    return _finish(ptr, pool, offsets, rows, owner, work, max_work, max_pool)
