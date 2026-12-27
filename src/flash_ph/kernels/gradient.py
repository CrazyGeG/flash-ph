"""Triton kernels for the steps between a search and the pairing: forest and gradient flow."""
from __future__ import annotations

import triton
import triton.language as tl

NO_EDGE = tl.constexpr(2 ** 63 - 1)
# Most replacements in one row of a boundary.
_STEPS = tl.constexpr(1 << 16)


@triton.jit
def choose_edges(I, J, COMPONENT, BEST, ACTIVE, count, round_, BLOCK: tl.constexpr):
    """Each component gets its first edge to another one, as ``edge << 32 | component``.

    ACTIVE is set for this round if there is such an edge.
    """
    e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(COMPONENT + tl.load(I + e, e < count, 0))
    b = tl.load(COMPONENT + tl.load(J + e, e < count, 0))
    edge = e.to(tl.int64) << 32
    tl.atomic_min(BEST + a, edge | b, a != b, sem="relaxed")
    tl.atomic_min(BEST + b, edge | a, a != b, sem="relaxed")
    if tl.max((a != b).to(tl.int32), 0) > 0:
        tl.atomic_or(ACTIVE + round_, 1, sem="relaxed")


@triton.jit
def join_components(COMPONENT, BEST, NEXT, OUT, JOINS, LONG, n, BLOCK: tl.constexpr):
    """Mark the chosen edges in JOINS, and follow them to a component for each point.

    Along the way, edges come earlier and earlier, until two components choose each other.
    That edge is marked once, and the smaller of both is the result. LONG is set if a way
    does not end after 32 steps. NEXT is prepared for the next round.
    """
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(NEXT + i, NO_EDGE, i < n)
    here = tl.load(COMPONENT + i, i < n, 0)
    link = tl.load(BEST + here)
    there = tl.where(link == NO_EDGE, here, link.to(tl.int32))
    after = tl.load(BEST + there)
    on = (after >> 32) < (link >> 32)
    tl.store(JOINS + (link >> 32), 1, (i == here) & (on | (here > there)))
    steps = 0
    while (tl.max(on.to(tl.int32), 0) != 0) & (steps < 32):
        here = tl.where(on, there, here)
        there = tl.where(on, after.to(tl.int32), there)
        link = after
        after = tl.load(BEST + there)
        on = (after >> 32) < (link >> 32)
        steps += 1
    if tl.max(on.to(tl.int32), 0) > 0:
        tl.atomic_or(LONG, 1, sem="relaxed")
    tl.store(OUT + i, tl.minimum(here, there), i < n)


@triton.jit
def births_in_boundaries(
    FACES, TRIANGLES, OUT, COUNT, CAPACITY, nothing, count,
    SLOTS: tl.constexpr, ROWS: tl.constexpr,
):
    """Replace the edges of ROWS triangles per program by paths until births are left.

    Row e of FACES has the two edges that replace e, (e, nothing) for a birth, or nothing
    twice. OUT gets keys ``triangle << 32 | birth`` for births that occur an odd number of
    times, or a single key ``triangle << 32 | nothing`` if SLOTS may not be enough for a row.
    """
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    slot = tl.arange(0, SLOTS)[None, :] + tl.full((ROWS, 1), 0, tl.int32)
    edge = tl.load(TRIANGLES + 3 * row[:, None].to(tl.int64) + slot,
                   (row[:, None] < count) & (slot < 3), nothing).to(tl.int64)
    a = tl.load(FACES + 2 * edge)
    b = tl.load(FACES + 2 * edge + 1)
    steps = 0
    long = tl.zeros([ROWS], tl.int1)
    live = tl.min(b) < nothing
    while live:
        # Of one pair per row, both edges are replaced. The second one needs a free slot.
        # The last pair goes first, so that few others wait even on very long paths.
        source = tl.max(tl.where(b < nothing, slot, -1), 1)
        target = tl.min(tl.where(a == nothing, slot, SLOTS), 1)
        long = long | ((source >= 0) & (target == SLOTS))
        take = source[:, None] == slot
        give = (source[:, None] >= 0) & (target[:, None] == slot)
        second = tl.sum(tl.where(take, b, 0), 1)
        edge = tl.where(take, a, second[:, None]).to(tl.int64)
        a = tl.where(take | give, tl.load(FACES + 2 * edge, take | give, 0), a)
        b = tl.where(take | give, tl.load(FACES + 2 * edge + 1, take | give, 0), b)
        steps += 1
        live = (tl.min(tl.where(long[:, None], nothing, b)) < nothing) & (steps < _STEPS)
    long = (long | (tl.min(b, 1) < nothing))[:, None]

    # Of equal births, the first one stays if their number is odd.
    same = (a[:, :, None] == a[:, None, :]).to(tl.int32)
    before = tl.where(slot[:, None, :] < slot[:, :, None], same, 0)
    keep = (a < nothing) & (tl.max(before, 2) == 0) & ((tl.sum(same, 2) & 1) == 1)
    keep = tl.where(long, slot == 0, keep)
    at = tl.cumsum(tl.reshape(keep, (SLOTS * ROWS,)).to(tl.int32), 0)
    base = tl.atomic_add(COUNT, tl.sum(keep.to(tl.int64)), sem="relaxed")
    at = base + tl.reshape(at, (ROWS, SLOTS)) - 1
    key = (row[:, None].to(tl.int64) << 32) | tl.where(long, nothing, a)
    tl.store(OUT + at, key, keep & (at < CAPACITY))
