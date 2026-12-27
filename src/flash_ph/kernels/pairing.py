"""Triton kernels that remove easy pairs from a sparse matrix over Z/2.

An entry is a key ``x << 32 | y``. In turn, x are rows (triangles) and columns
(births), and y the other axis. Both are numbered in elimination order: triangles
from the first to the last, births from the last to the first.

Adding an earlier vector to a later one, along either axis, keeps all pairs. A vector
with two entries y < z thus replaces y by z in every later vector, and one with a
single entry y removes it. If the vector is also the first one with y, then y is
paired with it, and after the replacement neither matters any more.
"""
from __future__ import annotations

import triton
import triton.language as tl

_NONE = tl.constexpr(2 ** 31 - 1)
_NO_LINK = tl.constexpr(2 ** 63 - 1)


@triton.jit
def _count(FIRST, EARLIEST, LAST, SIZE, x, y, valid):
    """First and last entry and size of each vector x, and the first vector with y."""
    tl.atomic_min(FIRST + x, y, valid, sem="relaxed")
    tl.atomic_min(EARLIEST + y, x, valid, sem="relaxed")
    tl.atomic_max(LAST + x, y, valid, sem="relaxed")
    tl.atomic_add(SIZE + x, 1, valid, sem="relaxed")


@triton.jit
def number_keys(
    KEYS, NUMBER, OUT, FIRST, EARLIEST, LAST, SIZE, count, births, BLOCK: tl.constexpr,
):
    """Turn keys ``triangle << 32 | edge`` into entries. NUMBER is 0 for other edges."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    key = tl.load(KEYS + i, i < count, 0)
    number = tl.load(NUMBER + (key & 4294967295), i < count, 0)
    x = (key >> 32).to(tl.int32)
    y = births - number
    _count(FIRST, EARLIEST, LAST, SIZE, x, y, number != 0)
    key = (key & -4294967296) | y.to(tl.int64)
    tl.store(OUT + i, tl.where(number == 0, -1, key), i < count)


@triton.jit
def short_vectors(
    FIRST, EARLIEST, LAST, SIZE, REMOVE, LINK, PAIR, count, births,
    COLUMNS: tl.constexpr, BLOCK: tl.constexpr,
):
    """Store what replaces y as ``x << 32 | z``, from the first short vector with y.

    REMOVE marks vectors that are paired or zero, and PAIR gets the triangle of a birth.
    """
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    y = tl.load(FIRST + x, x < count, 0)
    z = tl.load(LAST + x, x < count, 0)
    size = tl.load(SIZE + x, x < count, 0)
    # Equal entries cancel, so two of them replace nothing.
    short = (size == 1) | ((size == 2) & (z > y))
    paired = short & (tl.load(EARLIEST + y, short, -1) == x)
    zero = (y == z) & ((size & 1) == 0)
    tl.store(REMOVE + x, (paired | zero).to(tl.int32), x < count)
    link = (x.to(tl.int64) << 32) | tl.where(size == 1, _NONE, z).to(tl.int64)
    tl.atomic_min(LINK + y, link, short, sem="relaxed")
    if COLUMNS:
        tl.store(PAIR + (births - 1 - x), y, paired)
    else:
        tl.store(PAIR + (births - 1 - y), x, paired)


@triton.jit
def replace_entries(
    KEYS, REMOVE, LINK, OVERFLOW, FIRST, EARLIEST, LAST, SIZE, count, births,
    COLUMNS: tl.constexpr, FINAL: tl.constexpr, BLOCK: tl.constexpr,
):
    """Follow the links of earlier vectors, and swap both axes for the next pass.

    With FINAL, keys become ``triangle << 32 | number`` of a birth, from 1 on.
    OVERFLOW is set for very long chains, whose cost would be quadratic.
    """
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    key = tl.load(KEYS + i, i < count, -1)
    x = (key >> 32).to(tl.int32)
    y = key.to(tl.int32)
    keep = tl.load(REMOVE + x, key >= 0, 1) == 0
    link = tl.load(LINK + y, keep, _NO_LINK)
    active = (link >> 32) < x
    steps = 0
    while (tl.max(active.to(tl.int32), 0) != 0) & (steps < 64):
        y = tl.where(active, link.to(tl.int32), y)
        active = active & (y != _NONE)
        link = tl.load(LINK + y, active, _NO_LINK)
        active = (link >> 32) < x
        steps += 1
    if tl.max(active.to(tl.int32), 0) != 0:
        tl.atomic_or(OVERFLOW, 1, sem="relaxed")
    keep = keep & (y != _NONE)
    if FINAL:
        if COLUMNS:
            key = (y.to(tl.int64) << 32) | (births - x).to(tl.int64)
        else:
            key = (x.to(tl.int64) << 32) | (births - y).to(tl.int64)
    else:
        _count(FIRST, EARLIEST, LAST, SIZE, y, x, keep)
        key = (y.to(tl.int64) << 32) | x.to(tl.int64)
    tl.store(KEYS + i, tl.where(keep, key, -1), i < count)
