"""Pairing of H1 births with critical triangles, for Rips and Čech filtrations."""
from __future__ import annotations

import numpy as np
import torch
from numba import njit
from torch import Tensor

_ONE = np.uint64(1)
# The lower half of a key ``triangle << 32 | edge``.
LOW = (1 << 32) - 1
# Columns with more than one row per this many words are stored as words.
_LONG = 4
# Multiplying a single bit by this number moves its position to the top six bits.
_MAGIC = 0x03F79D71B4CB0A89
_POSITION = np.zeros(64, np.int64)
for _i in range(64):
    _POSITION[((1 << _i) * _MAGIC % 2 ** 64) >> 58] = _i
_MAGIC = np.uint64(_MAGIC)


@njit(cache=True, inline="always")
def _lowest(word):
    return _POSITION[((word & (~word + _ONE)) * _MAGIC) >> np.uint64(58)]


@njit(cache=True, inline="always")
def _flip(bits, mark, top, rows, begin, end):
    for k in range(begin, end):
        i = np.int64(rows[k])
        bits[i >> 6] ^= _ONE << np.uint64(i & 63)
        mark[i >> 12] |= _ONE << np.uint64((i >> 6) & 63)
        top[i >> 18] |= _ONE << np.uint64((i >> 12) & 63)


@njit(cache=True, inline="always")
def _first(bits, mark, top, after):
    """First set row. All rows below ``after`` are zero."""
    for t in range(after >> 18, len(top)):
        while top[t]:
            m = (t << 6) | _lowest(top[t])
            while mark[m]:
                w = (m << 6) | _lowest(mark[m])
                if bits[w]:
                    return (w << 6) | _lowest(bits[w])
                mark[m] &= mark[m] - _ONE
            top[t] &= top[t] - _ONE
    return -1


@njit(cache=True)
def _grown(array, used, needed):
    """A larger copy with room for ``needed`` more entries."""
    grown = np.empty(max(2 * len(array), used + needed), array.dtype)
    grown[:used] = array[:used]
    return grown


@njit(cache=True)
def reduce_columns(offsets, rows, n_rows):
    """Reduce a sparse matrix over Z/2, from its last column to its first.

    Column c holds the ascending rows ``rows[offsets[c]:offsets[c + 1]]``. Its
    pivot is its first row, after adding later columns with the same pivot.
    Returns the pivot of each column, or -1 for a column that vanishes.

    The working column is a bit set. Two coarser levels mark words that may be
    nonzero and are only cleaned while looking for the next pivot, so a flip
    needs no branch. The pivot only moves forward, so rows before it stay zero.
    Reduced columns are stored as rows, or as words of the bit set if they are
    long. Words are added many at a time, but not marked.
    """
    count = len(offsets) - 1
    bits = np.zeros((n_rows >> 6) + 1, np.uint64)
    mark = np.zeros((n_rows >> 12) + 1, np.uint64)
    top = np.zeros((n_rows >> 18) + 1, np.uint64)
    pivots = np.full(count, -1, np.int64)
    owner = np.full(n_rows, -1, np.int64)
    form = np.zeros(count, np.int8)  # 0: as given, 1: in pool, 2: in words
    start = np.zeros(count, np.int64)
    stop = np.zeros(count, np.int64)
    pool, used = np.empty(1 << 16, np.int32), 0
    words, filled = np.empty(1 << 14, np.uint64), 0
    for c in range(count - 1, -1, -1):
        begin, end = np.int64(offsets[c]), np.int64(offsets[c + 1])
        if begin == end:
            continue
        pivot = np.int64(rows[begin])
        if owner[pivot] < 0:
            owner[pivot] = c
            pivots[c] = pivot
            continue
        _flip(bits, mark, top, rows, begin, end)
        last = np.int64(rows[end - 1]) >> 6  # no word beyond it is in use
        marked = True
        while pivot >= 0 and owner[pivot] >= 0:
            other = owner[pivot]
            w = pivot >> 6
            if form[other] == 2:
                size = stop[other] - start[other]
                for k in range(size):
                    bits[w + k] ^= words[start[other] + k]
                last = max(last, w + size - 1)
                marked = False
            elif form[other] == 1:
                _flip(bits, mark, top, pool, start[other], stop[other])
                last = max(last, np.int64(pool[stop[other] - 1]) >> 6)
            else:
                begin, end = np.int64(offsets[other]), np.int64(offsets[other + 1])
                _flip(bits, mark, top, rows, begin, end)
                last = max(last, np.int64(rows[end - 1]) >> 6)
            if bits[w]:
                pivot = (w << 6) | _lowest(bits[w])
            elif marked:
                pivot = _first(bits, mark, top, pivot)
            else:
                while w <= last and not bits[w]:
                    w += 1
                pivot = (w << 6) | _lowest(bits[w]) if w <= last else -1
        if not marked:
            mark[:] = 0
            top[:] = 0
        if pivot < 0:
            continue

        # Store the column and clear the bit set.
        w0 = pivot >> 6
        size = last - w0 + 1
        length = 0
        if marked:
            for t in range(pivot >> 18, len(top)):
                level, top[t] = top[t], np.uint64(0)
                while level:
                    m = (t << 6) | _lowest(level)
                    level &= level - _ONE
                    block, mark[m] = mark[m], np.uint64(0)
                    while block:
                        w = (m << 6) | _lowest(block)
                        block &= block - _ONE
                        word, bits[w] = bits[w], np.uint64(0)
                        if used + length + 64 > len(pool):
                            pool = _grown(pool, used + length, 64)
                        while word:
                            pool[used + length] = (w << 6) | _lowest(word)
                            length += 1
                            word &= word - _ONE
        else:
            for w in range(w0, last + 1):
                word = bits[w]
                if used + length + 64 > len(pool):
                    pool = _grown(pool, used + length, 64)
                while word:
                    pool[used + length] = (w << 6) | _lowest(word)
                    length += 1
                    word &= word - _ONE
                if length * _LONG > size:
                    break
        if length * _LONG > size:
            if filled + size > len(words):
                words = _grown(words, filled, size)
            if marked:
                words[filled:filled + size] = 0
                for k in range(used, used + length):
                    i = np.int64(pool[k])
                    words[filled + (i >> 6) - w0] |= _ONE << np.uint64(i & 63)
            else:
                words[filled:filled + size] = bits[w0:last + 1]
            start[c], stop[c], form[c] = filled, filled + size, 2
            filled += size
        else:
            start[c], stop[c], form[c] = used, used + length, 1
            used += length
        if not marked:
            bits[w0:last + 1] = 0
        owner[pivot] = c
        pivots[c] = pivot
    return pivots


def cancel_pairs(entries: Tensor) -> Tensor:
    """Sorted entries that occur an odd number of times."""
    entries = entries.sort().values
    start = torch.ones_like(entries, dtype=torch.bool)
    torch.ne(entries[1:], entries[:-1], out=start[1:])
    start = start.nonzero()[:, 0]
    count = torch.diff(start, append=start.new_full((1,), len(entries)))
    return entries[start[count % 2 == 1]]


def killing_triangles(births: Tensor, boundary: Tensor, E: int, T: int) -> Tensor:
    """Triangle that ends the class of each birth, or -1.

    ``births`` are ascending edge ranks below E. ``boundary`` has a key
    ``triangle << 32 | edge`` for each edge of each of the T triangles, which are
    in filtration order. Edges other than births are paired in H0 and ignored.

    Classes are paired by cohomology: a column per birth, a row per triangle.
    """
    B, device = len(births), births.device
    column = torch.full((E,), -1, dtype=torch.long, device=device)
    column[births] = torch.arange(B, device=device)
    index = column[boundary & LOW]
    keep = index >= 0
    entries = (index[keep] << 32 | boundary[keep] >> 32).sort().values
    offsets = torch.searchsorted(entries, torch.arange(B + 1, device=device) << 32)
    pivots = reduce_columns(
        offsets.cpu().numpy(), (entries & LOW).int().cpu().numpy(), max(T, 1))
    return torch.from_numpy(pivots).to(device)
