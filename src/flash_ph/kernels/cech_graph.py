"""Triton kernels that find the edges and triangles of a Čech filtration in a graph.

They apply the rules of ``kernels.cech`` to the sorted neighbour lists of
``rips_graph``. Squared lengths come in float32, rounded once from float64 and
scaled so that the longest is at most 1. With L = |pq|^2, a point s has

    depth = (|pq|^2 - |ps|^2 - |qs|^2) / 2L,

which is positive if it is inside the ball of pq. The squared distances of s from
the middle of pq and from the line pq are (1/4 - depth) L and ``off`` L.

Every triangle below the cutoff with longest edge pq and no obtuse angle has the
centre of its ball at most sqrt(wide L) / 2 from the middle of pq. If
depth^2 > wide * off, s lies in all balls through p and q with such centres. Then
no needed triangle has pq as its longest edge.
"""
from __future__ import annotations

import triton
import triton.language as tl

from flash_ph.kernels.cech import _ball
from flash_ph.kernels.tiles import locate, lower_bound

# Bounds for the absolute error of ``depth`` and ``off`` from rounded squares.
_ERROR = tl.constexpr(1e-6)
# Relative margin of all comparisons of squares and balls.
_MARGIN = tl.constexpr(1e-5)
_FAR = tl.constexpr(3e18)


@triton.jit
def _wide(cut, L, error):
    """Upper bound: acute triangles give 1/3, those below the cutoff cut / L - 1.

    ``error`` is a bound for the relative error of L and the arithmetic here.
    """
    return tl.minimum(1 / 3, tl.maximum(cut / L * (1 + error) - 1, 0.0))


@triton.jit
def nearby_witnesses(
    X, SQUARE, NEAR, NEAR_RANK, TABLE, SIDES, PTR, NBR, RANK, blocks, steps,
    FACES, LEFT, COUNT, CAPACITY, n, d, begin, end, cut, error, LOOKUP: tl.constexpr,
):
    """Settle edges that a near neighbour rules out as longest edge.

    One program takes a point p and 32 edges pq with q > p at a time, and tests the
    32 nearest neighbours s of p from coordinates. FACES gets the edges ps and qs
    to the deepest s. The other edges go to LEFT as rows (rank, p, q, size), like
    those of ``orient``.
    """
    p = tl.program_id(0)
    lane = tl.arange(0, 32)
    start = tl.load(PTR + p)
    stop = tl.load(PTR + p + 1)
    on = start + lane < stop
    s = tl.load(NEAR + start + lane, on, 0)
    nearer = tl.load(NEAR_RANK + start + lane, on, 2147483647)
    at = lower_bound(NBR, start, stop, p, steps)
    while at < stop:
        e = tl.load(RANK + at + lane, at + lane < stop, -1)
        mine = (e >= begin) & (e < end)
        q = tl.load(NBR + at + lane, mine, 0)
        L = tl.load(SQUARE + e, mine, 1.0)
        inner = tl.zeros([32, 32], tl.float32)
        own = tl.zeros([32], tl.float32)
        for k in range(d):
            axis = X + k.to(tl.int64) * n
            origin = tl.load(axis + p)
            delta = tl.load(axis + s, on, 0.0) - origin
            own += delta * delta
            inner += delta[:, None] * (tl.load(axis + q, mine, 0.0) - origin)[None, :]
        # In units of L: products (s - p)(q - p) and squares |ps|^2.
        inner = inner / L[None, :]
        depth = inner - own[:, None] / L[None, :]
        skew = 2 * inner - 1
        off = tl.maximum(0.25 - depth - skew * skew * 0.25, 0.0)
        # Only earlier edges count. Far points could overflow.
        depth = tl.where(nearer[:, None] < e[None, :], depth, -1.0)
        sure = depth - error
        rules = (sure > 0) & (sure * sure > _wide(cut, L, _ERROR)[None, :] * (off + error))
        done = mine & (tl.max(rules.to(tl.int32), 0) > 0)
        pick = start + tl.argmax(depth, 0).to(tl.int32)
        m = tl.load(NEAR + pick, done, 0)
        other, _ = locate(TABLE, SIDES, PTR, NBR, blocks, steps, q, m, done, LOOKUP)
        out = FACES + 2 * e.to(tl.int64)
        tl.store(out, tl.load(NEAR_RANK + pick, done, 0), done)
        tl.store(out + 1, tl.load(RANK + other, done, 0), done)
        left = mine & ~done
        one = left.to(tl.int64)
        found = tl.sum(one, 0)
        if found > 0:
            slot = tl.atomic_add(COUNT, found) + tl.cumsum(one, 0) - 1
            size = lower_bound(NEAR_RANK, tl.where(left, start, 0),
                               tl.where(left, stop, 0), e, steps) - start
            left = left & (slot < CAPACITY)
            tl.store(LEFT + 4 * slot, e, left)
            tl.store(LEFT + 4 * slot + 1, p, left)
            tl.store(LEFT + 4 * slot + 2, q, left)
            tl.store(LEFT + 4 * slot + 3, size, left)
        at += 32


@triton.jit
def _least(values, lane, open_, flag):
    """Lane with the least value, whether its flag is set, and the value. All in one
    reduction, which is what costs time with many lanes."""
    key = values.to(tl.int32, bitcast=True).to(tl.int64) << 32
    key = key | tl.where(flag, 0, 1 << 30) | lane
    key = tl.min(tl.where(open_, key, 9223372036854775807), 0)
    low = (key >> 32).to(tl.int32).to(tl.float32, bitcast=True)
    return (key & 1073741823).to(tl.int32), (key & (1 << 30)) == 0, low


@triton.jit
def lens(
    ORDER, EDGES, SQUARE, NEAR, NEAR_RANK, NEAR_SQUARE, SQUARES, TABLE, SIDES, PTR, NBR,
    RANK, blocks, steps, FACES, COUNT, OUT, CAPACITY, cut,
    WIDTH: tl.constexpr, CENTRAL: tl.constexpr, LOOKUP: tl.constexpr,
):
    """Find an inner point and the needed triangles of one edge pq per program.

    The lanes hold the points x with |px| <= |pq|. EDGES has rows (rank, p, q, size),
    see ``orient``, and ORDER selects one of them. NEAR_SQUARE and SQUARES are the
    squared lengths in the lists by rank and by vertex.

    FACES gets the edges px and qx to the deepest point x, -1 if none is inside the
    ball of pq, or -3 if rounding leaves that open. OUT gets rows (pq, px, qx) for
    all triangles that no lane makes redundant. Each step computes the distances of
    one point y to the others. As a fourth point, y may make triangles redundant.
    As a third point, its own triangle is decided.
    """
    row = EDGES + 4 * tl.load(ORDER + tl.program_id(0))
    e = tl.load(row)
    q = tl.load(row + 2)
    L = tl.load(SQUARE + e)
    lane = tl.arange(0, WIDTH)
    valid = lane < tl.load(row + 3)
    start = tl.load(PTR + tl.load(row + 1))
    x = tl.load(NEAR + start + lane, valid, 0)
    place, hit = locate(TABLE, SIDES, PTR, NBR, blocks, steps, q, x, valid, LOOKUP)
    b = tl.load(NEAR_SQUARE + start + lane, hit, _FAR)
    a = tl.load(SQUARES + place, hit, _FAR)
    total = a + b
    deepest, _, low = _least(total, lane, hit, hit)
    inside = low < L * (1 - _MARGIN)
    code = tl.where(low > L * (1 + _MARGIN), -1, -3)
    m = tl.load(NEAR + start + deepest, inside, 0)
    place, _ = locate(TABLE, SIDES, PTR, NBR, blocks, steps, q, m, inside, LOOKUP)
    face = tl.load(NEAR_RANK + start + deepest, inside, 0)
    tl.store(FACES + 2 * e, tl.where(inside, face, code))
    face = tl.load(RANK + place, inside, 0)
    tl.store(FACES + 2 * e + 1, tl.where(inside, face, code))

    depth = (L - total) / L * 0.5
    skew = tl.where(hit, a - b, 0.0) / L
    off = tl.maximum(0.25 - depth - skew * skew * 0.25, 0.0)
    sure = depth - _ERROR
    # The largest value of ``wide`` that some point rules out.
    ruled = tl.max(tl.where(hit & (sure > 0), sure * sure / (off + _ERROR), 0.0), 0)
    if ruled <= _wide(cut, L, _ERROR):
        a = tl.where(hit, a, 1.0)
        b = tl.where(hit, b, 1.0)
        ball = _ball(L, a, b)
        limit = ball * (1 - _MARGIN)
        # The ball of pqx is that of pq then, smaller than that of acute triangles on
        # pq. Rounded balls would miss this for nearly right triangles.
        inner = hit & (total < L * (1 - _MARGIN))
        acute = (b - L) + a > 1e-6 * L
        todo = hit & (a <= L) & (b <= L) & (total >= L * (1 - _MARGIN)) & (limit < cut)
        # Each triangle has its own centre, at the distance that belongs to its ball.
        todo = todo & (ruled <= ball / L * (1 + 1e-6) - 1)
        free = hit
        steps_left = CENTRAL
        live = tl.max(todo.to(tl.int32), 0) > 0
        while live:
            # First the points closest to the middle of pq, then only third points.
            pick, third, _ = _least(total, lane, free & (todo | (steps_left > 0)), todo)
            y = tl.load(NEAR + start + pick)
            by = tl.load(NEAR_SQUARE + start + pick)
            place, _ = locate(TABLE, SIDES, PTR, NBR, blocks, steps, q, y, True, LOOKUP)
            ay = tl.load(SQUARES + place)
            bally = _ball(L, ay, by)
            bound = bally * (1 - _MARGIN)
            other = hit & (lane != pick)
            seen, near = locate(TABLE, SIDES, PTR, NBR, blocks, steps, y, x,
                                other & (todo | third), LOOKUP)
            h = tl.load(SQUARES + seen, near, 1.0)
            with_p = _ball(b, by, h)
            with_q = _ball(a, ay, h)
            cover = (bally < limit) | ((ay + by < L * (1 - _MARGIN)) & acute)
            cover = cover & near & (with_p < limit) & (with_q < limit)
            if third:
                drop = (ball < bound) | (inner & ((by - L) + ay > 1e-6 * L))
                drop = drop & near & (with_p < bound) & (with_q < bound)
                if tl.max(drop.to(tl.int32), 0) == 0:
                    slot = tl.atomic_add(COUNT, tl.full([], 1, tl.int64))
                    if slot < CAPACITY:
                        tl.store(OUT + 3 * slot, e)
                        tl.store(OUT + 3 * slot + 1, tl.load(NEAR_RANK + start + pick))
                        tl.store(OUT + 3 * slot + 2, tl.load(RANK + place))
            free = free & other
            todo = todo & other & ~cover
            steps_left -= 1
            live = tl.max(todo.to(tl.int32), 0) > 0


@triton.jit
def exact_inner(
    ORDER, EDGES, SQUARE, NEAR, NEAR_RANK, TABLE, SIDES, PTR, NBR, RANK, blocks, steps,
    FACES, margin, WIDTH: tl.constexpr, LOOKUP: tl.constexpr,
):
    """Decide with float64 squares whether a point lies in the ball of an edge."""
    row = EDGES + 4 * tl.load(ORDER + tl.program_id(0))
    e = tl.load(row)
    lane = tl.arange(0, WIDTH)
    valid = lane < tl.load(row + 3)
    at = tl.load(PTR + tl.load(row + 1)) + lane
    x = tl.load(NEAR + at, valid, 0)
    place, hit = locate(TABLE, SIDES, PTR, NBR, blocks, steps, tl.load(row + 2), x, valid, LOOKUP)
    first = tl.load(NEAR_RANK + at, hit, 0)
    second = tl.load(RANK + place, hit, 0)
    # Later edges are at least as long as this one.
    hit = hit & (second < e)
    total = tl.load(SQUARE + first, hit, 0.0) + tl.load(SQUARE + second, hit, 0.0)
    total = tl.where(hit, total, float("inf"))
    here = hit & (lane == tl.argmin(total, 0))
    inside = tl.min(total, 0) < tl.load(SQUARE + e) * (1 - tl.load(margin))
    tl.store(FACES + 2 * e, tl.where(inside, tl.sum(tl.where(here, first, 0), 0), -1))
    tl.store(FACES + 2 * e + 1, tl.where(inside, tl.sum(tl.where(here, second, 0), 0), -1))


@triton.jit
def pair_ranks(
    I, J, OUT, TABLE, SIDES, PTR, NBR, RANK, blocks, steps, count, edges,
    BLOCK: tl.constexpr, LOOKUP: tl.constexpr,
):
    """Ranks of listed pairs in the graph, or -1 for those that are no edges."""
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < count
    i = tl.load(I + index, valid, 0)
    j = tl.load(J + index, valid, 0)
    at, hit = locate(TABLE, SIDES, PTR, NBR, blocks, steps, i, j, valid, LOOKUP)
    rank = tl.load(RANK + at, hit, -1)
    tl.store(OUT + index, tl.where(rank < edges, rank, -1), valid)
