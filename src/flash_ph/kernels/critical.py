"""Triton kernels that classify the links of all edges of a Rips filtration.

The link of edge ab holds the common neighbours of a and b by earlier edges,
joined by the earlier edges among them. Edges are named by their rank.
"""
from __future__ import annotations

import triton
import triton.language as tl

_NONE = 2147483647


@triton.jit
def _rank_to(NBR, RANK, lo, hi, x, valid, steps):
    """Rank of the edge to x in a neighbour list sorted by vertex, or 2**31 - 1."""
    lo = tl.where(valid, lo, 0)
    hi = tl.where(valid, hi, 0)
    end = hi
    for _ in range(steps):
        mid = lo + ((hi - lo) >> 1)
        less = tl.load(NBR + mid, lo < hi, 0) < x
        lo = tl.where((lo < hi) & less, mid + 1, lo)
        hi = tl.where(less, hi, mid)
    hit = valid & (lo < end)
    hit = hit & (tl.load(NBR + lo, hit, -1) == x)
    return tl.load(RANK + lo, hit, 2147483647)


@triton.jit
def closes_triangle(EDGES, EDGE, NEAR, PTR, NBR, RANK, OUT, count, steps, BLOCK: tl.constexpr):
    """Whether the link of each edge has a vertex. Tries close neighbours of a first."""
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < count
    e = tl.load(EDGES + index, valid, 0)
    row = EDGE + 4 * e.to(tl.int64)
    b = tl.load(row + 1, valid, 0)
    at = tl.load(row + 2, valid, 0)
    stop = at + tl.load(row + 3, valid, 0)
    lo = tl.load(PTR + b, valid, 0)
    hi = tl.load(PTR + b + 1, valid, 0)
    found = tl.full((BLOCK,), False, tl.int1)
    live = valid & (at < stop)
    while tl.sum(live.to(tl.int32), 0) > 0:
        x = tl.load(NEAR + at, live, -1)
        found = found | (live & (_rank_to(NBR, RANK, lo, hi, x, live, steps) < e))
        at = at + 1
        live = live & ~found & (at < stop)
    tl.store(OUT + index, found.to(tl.int8), valid)


@triton.jit
def link_components(
    EDGES, EDGE, NEAR, NEAR_RANK, PTR, NBR, RANK,
    FACES, COUNT, OUT, CAPACITY, steps, WIDTH: tl.constexpr,
):
    """Search the link of one edge per program, with one lane per earlier neighbour of a.

    FACES gets the edges ax and bx to the vertex x whose longer edge comes
    first, or -1 for an empty link. Every component without x adds a row
    (edge, edge to a, edge to b) of one of its vertices to OUT.
    """
    e = tl.load(EDGES + tl.program_id(0))
    row = EDGE + 4 * e.to(tl.int64)
    b = tl.load(row + 1)
    lane = tl.arange(0, WIDTH)
    valid = lane < tl.load(row + 3)
    at = tl.load(row + 2) + lane
    x = tl.load(NEAR + at, valid, -1)
    to_a = tl.load(NEAR_RANK + at, valid, 2147483647)
    to_b = _rank_to(NBR, RANK, tl.load(PTR + b), tl.load(PTR + b + 1), x, valid, steps)
    member = valid & (to_b < e)
    later = tl.where(member, tl.maximum(to_a, to_b), 2147483647)
    best = tl.min(later, 0)
    some = best < 2147483647
    root = member & (later == best)
    tl.store(FACES + 2 * e, tl.where(some, tl.sum(tl.where(root, to_a, 0), 0), -1))
    tl.store(FACES + 2 * e + 1, tl.where(some, tl.sum(tl.where(root, to_b, 0), 0), -1))

    # Visit reached vertices first. If none is left, the rest of the link is
    # not connected to them.
    front = root
    todo = member & ~root
    live = tl.sum(todo.to(tl.int32), 0) > 0
    while live:
        order = tl.where(front, lane, tl.where(todo, WIDTH + lane, 2 * WIDTH))
        pick = tl.min(order, 0)
        here = lane == (pick % WIDTH)
        if pick >= WIDTH:
            slot = tl.atomic_add(COUNT, tl.full([], 1, tl.int64))
            if slot < CAPACITY:
                tl.store(OUT + 3 * slot, e)
                tl.store(OUT + 3 * slot + 1, tl.sum(tl.where(here, to_a, 0), 0))
                tl.store(OUT + 3 * slot + 2, tl.sum(tl.where(here, to_b, 0), 0))
        todo = todo & ~here
        front = front & ~here
        y = tl.sum(tl.where(here, x, 0), 0)
        rank = _rank_to(NBR, RANK, tl.load(PTR + y), tl.load(PTR + y + 1), x, todo, steps)
        reached = todo & (rank < e)
        front = front | reached
        todo = todo & ~reached
        live = tl.sum(todo.to(tl.int32), 0) > 0


@triton.jit
def _any(words):
    return tl.sum((words != 0).to(tl.int32), 0) > 0


@triton.jit
def _first_bit(words, lane):
    """Position of the first set bit, and whether there is one."""
    i = tl.min(tl.where(words != 0, lane, 1 << 25), 0)
    some = i < (1 << 25)
    word = tl.sum(tl.where(lane == i, words, 0), 0)
    # The exponent of a power of two is its bit number, also for the sign bit.
    power = (word & -word).to(tl.float32).to(tl.int32, bitcast=True)
    return tl.where(some, 32 * i + ((power >> 23) & 255) - 127, 0), some


@triton.jit
def _row(GRAPH, RANKS, y, N, W, lane, on, e, EXACT: tl.constexpr):
    """Neighbours of y as bits: in a stored graph, or by edges before e."""
    if EXACT:
        bit = tl.arange(0, 32)[None, :]
        x = 32 * lane[:, None] + bit
        rank = tl.load(RANKS + y * N + x, on[:, None] & (x < N), 2147483647)
        return tl.sum(tl.where(rank < e, 1 << bit, 0), 1)
    else:
        return tl.load(GRAPH + y * W + lane, on, 0)


@triton.jit
def connected_links(
    EDGES, EDGE, GRAPH, BITS, RANKS, FACES, N, W, BACK,
    WORDS: tl.constexpr, TRIES: tl.constexpr, EXACT: tl.constexpr,
):
    """Prove that the link of an edge is connected, one edge per program.

    BITS[k] is the adjacency matrix of a graph older than the edge, BITS[k + 1]
    that of a newer one. Common neighbours in the older graph are certain
    members of the link, those in the newer one are all possible members. If
    edges of the older graph connect every possible member to one certain
    member through certain ones, the link is connected.

    With EXACT, rows of the rank matrix give the link itself instead.
    FACES gets the two edges to that certain member, or -2 without a proof.
    """
    index = tl.program_id(0)
    e = tl.load(EDGES + index)
    a = tl.load(EDGE + 4 * e.to(tl.int64))
    b = tl.load(EDGE + 4 * e.to(tl.int64) + 1)
    lane = tl.arange(0, WORDS)
    on = lane < W
    size = N * W
    old = BITS + tl.load(GRAPH + index) * size
    if EXACT:
        possible = _row(old, RANKS, a, N, W, lane, on, e, EXACT)
        possible = possible & _row(old, RANKS, b, N, W, lane, on, e, EXACT)
        certain = possible
        y, ok = _first_bit(possible, lane)
    else:
        new = old + size
        possible = tl.load(new + a * W + lane, on, 0) & tl.load(new + b * W + lane, on, 0)
        # A common neighbour in a much older graph lies between a and b and sees
        # most of the link.
        far = BITS + tl.maximum(tl.load(GRAPH + index) - BACK, 0) * size
        centre = tl.load(far + a * W + lane, on, 0) & tl.load(far + b * W + lane, on, 0)
        y, ok = _first_bit(centre, lane)
        # Without a branch, which Triton 3.1 and 3.2 cannot compile here.
        certain = tl.load(old + a * W + lane, on & ~ok, 0)
        certain = certain & tl.load(old + b * W + lane, on & ~ok, 0)
        other, some = _first_bit(certain, lane)
        y = tl.where(ok, y, other)
        ok = ok | some
    reached = tl.where(lane == (y >> 5), 1 << (y & 31), 0)
    reached = reached | (_row(old, RANKS, y, N, W, lane, on & ok, e, EXACT) & possible)
    todo = tl.where(ok, possible & ~reached, 0)
    live = _any(todo)
    if live:
        if not EXACT:
            certain = tl.load(old + a * W + lane, on, 0) & tl.load(old + b * W + lane, on, 0)
        skip = tl.zeros([WORDS], tl.int32)
        tries = 0
        while live:
            z, more = _first_bit(todo & ~skip, lane)
            bit = tl.where((lane == (z >> 5)) & more, 1 << (z & 31), 0)
            row = _row(old, RANKS, z, N, W, lane, on & more, e, EXACT)
            touch = _any(row & reached & certain)
            through = _any(bit & certain)
            gain = bit | tl.where(through, row & possible, 0)
            reached = tl.where(touch, reached | gain, reached)
            # Look again at skipped vertices once something new is reached.
            skip = tl.where(touch, 0, skip | bit)
            todo = possible & ~reached
            tries = tries + 1
            left = _any(todo)
            live = left & _any(todo & ~skip) & (tries < TRIES)
            ok = ~left
    tl.store(FACES + 2 * e, tl.where(ok, tl.load(RANKS + a * N + y), -2))
    tl.store(FACES + 2 * e + 1, tl.where(ok, tl.load(RANKS + b * N + y), -2))


@triton.jit
def open_candidates(
    M, OUT, COUNT, GAVE_UP, CAPACITY, N, least, WIDTH: tl.constexpr, TRIES: tl.constexpr,
):
    """Find pairs ab of length at least ``least`` that may have an empty link.

    Edges of equal length keep the order of the tiles. Among those at one point,
    this is the order of their other ends.

    One program per point a. It takes the nearest point b that is left, the first
    one of several, and drops every c for which edge bc comes before ac. Edge ab
    does so as well, which puts b into the link of ac. All pairs with an empty link
    are taken at both ends, and written for a < b. GAVE_UP is set if some point
    needs more than TRIES steps.
    """
    a = tl.program_id(0)
    lane = tl.arange(0, WIDTH)
    on = lane < N
    row = tl.load(M + a * N + lane, on, float("inf"))
    left = (row >= least) & (row < float("inf"))
    tries = 0
    live = tl.sum(left.to(tl.int32), 0) > 0
    while live:
        nearest = tl.min(tl.where(left, row, float("inf")), 0)
        b = tl.min(tl.where(left & (row == nearest), lane, WIDTH), 0)
        if b > a:
            slot = tl.atomic_add(COUNT, 1, sem="relaxed")
            if slot < CAPACITY:
                tl.store(OUT + 2 * slot, a)
                tl.store(OUT + 2 * slot + 1, b)
        other = tl.load(M + b * N + lane, on, float("inf"))
        left = left & (lane != b) & ~((other < row) | ((other == row) & (b < a)))
        tries = tries + 1
        more = tl.sum(left.to(tl.int32), 0) > 0
        live = more & (tries < TRIES)
    if tl.sum(left.to(tl.int32), 0) > 0:
        tl.store(GAVE_UP, 1)


@triton.jit
def has_link(M, PAIRS, OUT, N, WIDTH: tl.constexpr):
    """Whether the link of each pair ab has a point x: edges ax and bx come before ab."""
    pair = tl.program_id(0)
    a = tl.load(PAIRS + 2 * pair)
    b = tl.load(PAIRS + 2 * pair + 1)
    lane = tl.arange(0, WIDTH)
    on = lane < N
    length = tl.load(M + a * N + b)
    to_a = tl.load(M + a * N + lane, on, float("inf"))
    to_b = tl.load(M + b * N + lane, on, float("inf"))
    inside = (to_a < length) | ((to_a == length) & (lane < b))
    inside = inside & ((to_b < length) | ((to_b == length) & (lane < a)))
    tl.store(OUT + pair, tl.sum(inside.to(tl.int32), 0))
