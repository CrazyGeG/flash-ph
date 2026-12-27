"""Triton kernels for Čech edges and triangles beyond the limit of a graph.

They work from coordinates X by axis in float32, with the points in spatial order. The
first kernels settle most pairs with near neighbours, which the graph has. The others
scan the points near a pair or triangle. CENTRE and RADIUS are balls around blocks of
SIZE consecutive points, which tell what blocks to skip. For the notation and
the rules see ``kernels.cech_graph``.
"""
from __future__ import annotations

import triton
import triton.language as tl

from flash_ph.kernels.cech_graph import _least, _wide
from flash_ph.kernels.cech_stream import _ball


@triton.jit
def open_blocks(
    X, CENTRE, RADIUS, NEAR, PTR, LEFT, COUNT, CAPACITY, n, d, blocks, low, high, error,
    OWNER: tl.constexpr,
):
    """List blocks of 32 points q that may have a pair pq which no near neighbour settles.

    One program tests the 32 nearest neighbours s of p against balls around the blocks,
    from that of p on. Pairs have a length from ``low`` to ``high``. A pair is settled
    if s is inside its ball. With OWNER, s must rule out pq as longest edge of a needed
    triangle, for which it has to lie in a narrower cone around the direction of q.
    """
    p = tl.program_id(0)
    at = tl.load(PTR + p) + tl.arange(0, 32)
    on = at < tl.load(PTR + p + 1)
    s = tl.load(NEAR + at, on, 0)
    first = p >> 5
    while first < blocks:
        block = first + tl.arange(0, 32)
        valid = block < blocks
        radius = tl.load(RADIUS + block, valid, 0.0)
        inner = tl.zeros([32, 32], tl.float32)
        own = tl.zeros([32], tl.float32)
        far = tl.zeros([32], tl.float32)
        for k in range(d):
            origin = tl.load(X + k.to(tl.int64) * n + p)
            delta = tl.load(X + k.to(tl.int64) * n + s, on, 0.0) - origin
            across = tl.load(CENTRE + k.to(tl.int64) * blocks + block, valid, 0.0) - origin
            own += delta * delta
            far += across * across
            inner += delta[:, None] * across[None, :]
        far = tl.sqrt(far)
        reach = far + radius
        short = tl.sqrt(own)[:, None]
        if OWNER:
            # With t the angle between ps and pq, and r = |ps| / |pq|, the test is
            # sqrt(3) (cos t - r) > sin t. Both t and r are largest for one q. The depth
            # r (cos t - r) has to be clear as well, which excludes s very close to p.
            apart = tl.where(far > radius * 1.01, far, 1.0)
            sine = tl.where(far > radius * 1.01, radius / apart, 1.0)
            cosine = tl.sqrt(tl.maximum(1 - sine * sine, 0.0))
            size = tl.where(short > 0, short, 1.0)
            cos = tl.minimum(inner / (size * apart[None, :]), 1.0)
            sin = tl.sqrt(tl.maximum(1 - cos * cos, 0.0))
            most = cos * cosine[None, :] - sin * sine[None, :]
            least = short / (apart - tl.minimum(radius, 0.995 * apart))[None, :]
            gain = 1.732 * (most - least) - (sin * cosine[None, :] + cos * sine[None, :])
            # If t is small, the error of its sine is up to the root of that of the squares.
            clear = short / (apart + radius)[None, :] * (most - least) > 4 * error
            closed = (cos > 0) & (gain > 4 * error + 2 * tl.sqrt(error)) & clear
            closed = closed & (far > radius * 1.01)[None, :]
        else:
            # The least product (s - p)(q - p) for q in the ball around the block.
            gain = inner - short * radius[None, :] - own[:, None]
            closed = gain > error * (reach * reach)[None, :]
        closed = tl.max((on[:, None] & closed).to(tl.int32), 0)
        left = valid & (closed == 0) & (far - radius < high) & (reach > low)
        one = left.to(tl.int64)
        found = tl.sum(one, 0)
        if found > 0:
            slot = tl.atomic_add(COUNT, found) + tl.cumsum(one, 0) - 1
            left = left & (slot < CAPACITY)
            tl.store(LEFT + 2 * slot, p, left)
            tl.store(LEFT + 2 * slot + 1, block, left)
        first += 32


@triton.jit
def _settled(inner, own, L, on, cut, error, OWNER: tl.constexpr):
    """Pairs that one of the points s settles, from products (s - p)(q - p) and |ps|^2."""
    unit = tl.where(L > 0, L, 1.0)
    inner = inner / unit
    depth = inner - own / unit
    sure = depth - error
    if OWNER:
        skew = 2 * inner - 1
        off = tl.maximum(0.25 - depth - skew * skew * 0.25, 0.0)
        rules = (sure > 0) & (sure * sure > _wide(cut, unit, error) * (off + error))
    else:
        rules = sure > 0
    return tl.max((on & rules).to(tl.int32), 0) > 0


@triton.jit
def later_pairs(
    X, NEAR, PTR, SAMPLE, BLOCKS, LEFT, COUNT, CAPACITY, n, d, begin, end, error,
    OWNER: tl.constexpr,
):
    """List pairs pq that neither near neighbours of p nor a sample settle.

    One program takes a point p and a block of points q > p. The squared lengths of
    the pairs may lie between ``begin`` and ``end``.
    """
    p = tl.load(BLOCKS + 2 * tl.program_id(0))
    lane = tl.arange(0, 32)
    q = tl.load(BLOCKS + 2 * tl.program_id(0) + 1) * 32 + lane
    left = (p < q) & (q < n)
    L = tl.zeros([32], tl.float32)
    for k in range(d):
        axis = X + k.to(tl.int64) * n
        delta = tl.load(axis + q, left, 0.0) - tl.load(axis + p)
        L += delta * delta
    left = left & (L >= begin * (1 - error)) & (L < end * (1 + error))
    for part in tl.static_range(2):
        if tl.max(left.to(tl.int32), 0) > 0:
            if part == 0:
                at = tl.load(PTR + p) + lane
                on = at < tl.load(PTR + p + 1)
                s = tl.load(NEAR + at, on, 0)
            else:
                s = tl.load(SAMPLE + lane)
                on = s != p
            inner = tl.zeros([32, 32], tl.float32)
            own = tl.zeros([32], tl.float32)
            for k in range(d):
                axis = X + k.to(tl.int64) * n
                origin = tl.load(axis + p)
                delta = tl.load(axis + s, on, 0.0) - origin
                own += delta * delta
                inner += delta[:, None] * (tl.load(axis + q, left, 0.0) - origin)[None, :]
            on = on[:, None] & (s[:, None] != q[None, :])
            left = left & ~_settled(inner, own[:, None], L[None, :], on, end, error, OWNER)
    one = left.to(tl.int64)
    found = tl.sum(one, 0)
    if found > 0:
        slot = tl.atomic_add(COUNT, found) + tl.cumsum(one, 0) - 1
        left = left & (slot < CAPACITY)
        tl.store(LEFT + 2 * slot, p, left)
        tl.store(LEFT + 2 * slot + 1, q, left)


@triton.jit
def other_end(X, NEAR, PTR, PAIRS, OUT, count, n, d, end, error, OWNER: tl.constexpr):
    """Repeat the test of ``later_pairs`` with the neighbours of q, for listed pairs."""
    index = tl.program_id(0) * 32 + tl.arange(0, 32)
    valid = index < count
    p = tl.load(PAIRS + 2 * index, valid, 0)
    q = tl.load(PAIRS + 2 * index + 1, valid, 0)
    at = tl.load(PTR + q)[None, :] + tl.arange(0, 32)[:, None]
    on = valid[None, :] & (at < tl.load(PTR + q + 1)[None, :])
    s = tl.load(NEAR + at, on, 0)
    on = on & (s != p[None, :])
    L = tl.zeros([32], tl.float32)
    own = tl.zeros([32, 32], tl.float32)
    inner = tl.zeros([32, 32], tl.float32)
    for k in range(d):
        axis = X + k.to(tl.int64) * n
        origin = tl.load(axis + q)
        across = tl.load(axis + p) - origin
        delta = tl.load(axis + s, on, 0.0) - origin[None, :]
        L += across * across
        own += delta * delta
        inner += delta * across[None, :]
    done = _settled(inner, own, L[None, :], on, end, error, OWNER)
    tl.store(OUT + index, 1 - done.to(tl.int32), valid)


@triton.jit
def _distance(X, CENTRE, point, block, valid, n, d, blocks):
    """Distance from a point to the centres of blocks."""
    total = tl.zeros_like(block).to(tl.float32)
    for k in range(d):
        t = tl.load(CENTRE + k.to(tl.int64) * blocks + block, valid, 0.0)
        t = t - tl.load(X + k.to(tl.int64) * n + point)
        total += t * t
    return tl.sqrt(total)


@triton.jit
def _from_middle(X, CENTRE, p, q, block, valid, n, d, blocks):
    """Distance from the middle of pq to the centres of blocks."""
    total = tl.zeros_like(block).to(tl.float32)
    for k in range(d):
        axis = X + k.to(tl.int64) * n
        t = tl.load(CENTRE + k.to(tl.int64) * blocks + block, valid, 0.0)
        t = t - 0.5 * (tl.load(axis + p) + tl.load(axis + q))
        total += t * t
    return tl.sqrt(total)


@triton.jit
def _squares(X, s, on, p, q, n, d, DT: tl.constexpr):
    """|ps|^2 and |qs|^2 for several points s, each a sum of rounded squares."""
    a = tl.zeros_like(s).to(DT)
    b = tl.zeros_like(s).to(DT)
    for k in range(d):
        axis = X + k.to(tl.int64) * n
        c = tl.load(axis + s, on, 0.0).to(DT)
        t = c - tl.load(axis + p).to(DT)
        a += t * t
        t = c - tl.load(axis + q).to(DT)
        b += t * t
    return a, b


@triton.jit
def _square(X, p, q, n, d, DT: tl.constexpr):
    total = tl.full([], 0.0, DT)
    for k in range(d):
        axis = X + k.to(tl.int64) * n
        t = tl.load(axis + p).to(DT) - tl.load(axis + q).to(DT)
        total += t * t
    return total


@triton.jit
def deepest_points(
    X, Y, CENTRE, RADIUS, I, J, OUT, n, d, blocks, error, margin, DT: tl.constexpr,
    STOP: tl.constexpr, SIZE: tl.constexpr,
):
    """The point s inside the ball of each pair pq with the least |ps|^2 + |qs|^2, or -1.

    With STOP, one that is clearly inside is enough. Only blocks that meet the ball are
    scanned, the closest to its centre first. The sums use the coordinates Y, which may
    have another scale.
    """
    e = tl.program_id(0)
    p = tl.load(I + e)
    q = tl.load(J + e)
    lane = tl.arange(0, SIZE)
    half = 0.5 * tl.sqrt(_square(X, p, q, n, d, tl.float32))
    enough = _square(Y, p, q, n, d, DT) * (1 - margin)
    best = tl.full([], float("inf"), DT)
    at = tl.full([], -1, tl.int32)
    first = 0
    while first < blocks:
        block = first + lane
        valid = block < blocks
        far = _from_middle(X, CENTRE, p, q, block, valid, n, d, blocks)
        near = far * (1 - error) <= half * (1 + error) + tl.load(RADIUS + block, valid, 0.0)
        near = near & valid
        pick, _, low = _least(far, lane, near, near)
        while low < 3e38:
            s = (first + pick) * SIZE + lane
            on = (s < n) & (s != p) & (s != q)
            a, b = _squares(Y, s, on, p, q, n, d, DT)
            total = tl.where(on, a + b, float("inf"))
            value = tl.min(total, 0)
            here = (first + pick) * SIZE + tl.argmin(total, 0).to(tl.int32)
            at = tl.where(value < best, here, at)
            best = tl.minimum(best, value)
            near = near & (lane != pick)
            if STOP:
                near = near & (best >= enough)
            pick, _, low = _least(far, lane, near, near)
        first += SIZE
        if STOP:
            first = tl.where(best < enough, blocks, first)
    tl.store(OUT + e, at)


@triton.jit
def late_triangles(
    X, CENTRE, RADIUS, I, J, OUT, COUNT, CAPACITY, n, d, blocks, cut, error, margin,
    SIZE: tl.constexpr, K: tl.constexpr,
):
    """List triangles pqr with longest edge pq that few points leave, as rows (pair, r).

    The first pass applies rule 4 to the points in the ball of pq. The second one takes
    the points r at most |pq| from both ends. Of each quarter of the lanes, the point
    closest to the middle of pq is tried as fourth point.
    """
    e = tl.program_id(0)
    p = tl.load(I + e)
    q = tl.load(J + e)
    lane = tl.arange(0, SIZE)
    L = _square(X, p, q, n, d, tl.float32)
    length = tl.sqrt(L)
    wide = _wide(cut, L, error)
    row = tl.arange(0, SIZE // K)[:, None]
    best = tl.full([K], 3e18, tl.float32)
    w = tl.full([K], 0, tl.int32)
    ruled = tl.full([], 0.0, tl.float32)
    first = 0
    while first < blocks:
        block = first + lane
        valid = block < blocks
        far = _from_middle(X, CENTRE, p, q, block, valid, n, d, blocks)
        near = far * (1 - error) <= 0.5 * length * (1 + error) + tl.load(
            RADIUS + block, valid, 0.0)
        near = near & valid
        pick, _, low = _least(far, lane, near, near)
        while low < 3e38:
            s = (first + pick) * SIZE + lane
            on = (s < n) & (s != p) & (s != q)
            a, b = _squares(X, s, on, p, q, n, d, tl.float32)
            total = tl.where(on, a + b, 3e18)
            depth = (L - total) / L * 0.5
            skew = tl.where(on, a - b, 0.0) / L
            off = tl.maximum(0.25 - depth - skew * skew * 0.25, 0.0)
            sure = depth - error
            rule = tl.where(on & (sure > 0), sure * sure / (off + error), 0.0)
            ruled = tl.maximum(ruled, tl.max(rule, 0))
            part = tl.reshape(total, [SIZE // K, K])
            value = tl.min(part, 0)
            here = row == tl.argmin(part, 0).to(tl.int32)[None, :]
            here = tl.sum(tl.where(here, tl.reshape(s, [SIZE // K, K]), 0), 0)
            w = tl.where(value < best, here, w)
            best = tl.minimum(best, value)
            near = near & (lane != pick) & (ruled <= wide)
            pick, _, low = _least(far, lane, near, near)
        first = tl.where(ruled <= wide, first + SIZE, blocks)

    if ruled <= wide:
        use = best < 2 * L
        wp = tl.zeros([K], tl.float32)
        wq = tl.zeros([K], tl.float32)
        for k in range(d):
            axis = X + k.to(tl.int64) * n
            y = tl.load(axis + w)
            t = y - tl.load(axis + p)
            wp += t * t
            t = y - tl.load(axis + q)
            wq += t * t
        wp = tl.where(use, wp, 0.0)[:, None]
        wq = tl.where(use, wq, 0.0)[:, None]
        base = _ball(L, wp, wq, margin, UP=True)
        inner = wp + wq < L * (1 - margin)
        for first in range(0, blocks, SIZE):
            block = first + lane
            valid = block < blocks
            radius = tl.load(RADIUS + block, valid, 0.0)
            far = _from_middle(X, CENTRE, p, q, block, valid, n, d, blocks)
            # All points of a block well inside the ball make obtuse triangles.
            near = far * (1 + error) + radius >= 0.5 * length * (1 - 2 * margin)
            reach = length * (1 + 2 * margin) + radius
            near = near & (_distance(X, CENTRE, p, block, valid, n, d, blocks)
                           * (1 - error) <= reach)
            near = near & (_distance(X, CENTRE, q, block, valid, n, d, blocks)
                           * (1 - error) <= reach)
            near = near & valid
            pick, _, low = _least(far, lane, near, near)
            while low < 3e38:
                r = (first + pick) * SIZE + lane
                ok = (r < n) & (r != p) & (r != q)
                b, a = _squares(X, r, ok, p, q, n, d, tl.float32)
                ok = ok & (a <= L * (1 + margin)) & (b <= L * (1 + margin))
                ok = ok & (a + b >= L * (1 - margin))
                a = tl.where(ok, a, 1.0)
                b = tl.where(ok, b, 1.0)
                value = _ball(L, a, b, margin, UP=False)
                ok = ok & (value * (1 - margin) < cut)
                ok = ok & (_ball(L, a, b, margin, UP=True) / L * (1 + 1e-6) - 1 >= ruled)
                if tl.max(ok.to(tl.int32), 0) > 0:
                    wr = tl.zeros([K, SIZE], tl.float32)
                    for k in range(d):
                        axis = X + k.to(tl.int64) * n
                        t = tl.load(axis + w)[:, None] - tl.load(axis + r, ok, 0.0)[None, :]
                        wr += t * t
                    pair = use[:, None] & ok[None, :]
                    wr = tl.where(pair, wr, 0.0)
                    limit = (value * (1 - margin))[None, :]
                    acute = ((b - L) + a > margin * L)[None, :]
                    cone = pair & ((base < limit) | (inner & acute))
                    cone = cone & (_ball(b[None, :], wp, wr, margin, UP=True) < limit)
                    cone = cone & (_ball(a[None, :], wq, wr, margin, UP=True) < limit)
                    ok = ok & (tl.max(cone.to(tl.int32), 0) == 0)
                    one = ok.to(tl.int64)
                    found = tl.sum(one, 0)
                    if found > 0:
                        slot = tl.atomic_add(COUNT, found) + tl.cumsum(one, 0) - 1
                        ok = ok & (slot < CAPACITY)
                        tl.store(OUT + 2 * slot, e, ok)
                        tl.store(OUT + 2 * slot + 1, r, ok)
                near = near & (lane != pick)
                pick, _, low = _least(far, lane, near, near)


@triton.jit
def redundant(
    X, CENTRE, RADIUS, P, Q, R, OUT, n, d, blocks, error, margin, SIZE: tl.constexpr,
):
    """1 for each triangle pqr that some point near its ball makes redundant, else 0."""
    e = tl.program_id(0)
    p = tl.load(P + e)
    q = tl.load(Q + e)
    r = tl.load(R + e)
    lane = tl.arange(0, SIZE)
    pq = _square(X, p, q, n, d, tl.float32)
    pr = _square(X, p, r, n, d, tl.float32)
    qr = _square(X, q, r, n, d, tl.float32)
    low_ball = _ball(pq, pr, qr, margin, UP=False)
    limit = low_ball * (1 - margin)
    acute = (pr - pq) + qr > margin * pq
    # Weights of the corners for the centre of the ball, which only chooses blocks.
    u = qr * tl.maximum(pq + pr - qr, 0.0)
    v = pr * tl.maximum(pq + qr - pr, 0.0)
    t = pq * tl.maximum(pr + qr - pq, 0.0)
    unit = u + v + t
    u = tl.where(unit > 0, u / unit, 0.5)
    v = tl.where(unit > 0, v / unit, 0.5)
    t = tl.where(unit > 0, t / unit, 0.0)
    reach = 0.5 * tl.sqrt(low_ball) * (1 + 10 * margin)
    hit = tl.full([], 0, tl.int32)
    first = 0
    while first < blocks:
        block = first + lane
        valid = block < blocks
        far = tl.zeros([SIZE], tl.float32)
        for k in range(d):
            axis = X + k.to(tl.int64) * n
            middle = u * tl.load(axis + p) + v * tl.load(axis + q) + t * tl.load(axis + r)
            step = tl.load(CENTRE + k.to(tl.int64) * blocks + block, valid, 0.0) - middle
            far += step * step
        far = tl.sqrt(far)
        near = valid & (far <= reach + tl.load(RADIUS + block, valid, 0.0))
        pick, _, low = _least(far, lane, near, near)
        while low < 3e38:
            s = (first + pick) * SIZE + lane
            on = (s < n) & (s != p) & (s != q) & (s != r)
            a, b = _squares(X, s, on, p, q, n, d, tl.float32)
            c = tl.zeros([SIZE], tl.float32)
            for k in range(d):
                axis = X + k.to(tl.int64) * n
                step = tl.load(axis + s, on, 0.0) - tl.load(axis + r)
                c += step * step
            on = on & (a < limit) & (b < limit) & (c < limit)
            a = tl.where(on, a, 1.0)
            b = tl.where(on, b, 1.0)
            c = tl.where(on, c, 1.0)
            inner = acute & (a + b < pq * (1 - margin))
            on = on & ((_ball(pq, a, b, margin, UP=True) < limit) | inner)
            on = on & (_ball(pr, a, c, margin, UP=True) < limit)
            on = on & (_ball(qr, b, c, margin, UP=True) < limit)
            hit = tl.maximum(hit, tl.max(on.to(tl.int32), 0))
            near = near & (lane != pick) & (hit == 0)
            pick, _, low = _least(far, lane, near, near)
        first = tl.where(hit == 0, first + SIZE, blocks)
    tl.store(OUT + e, hit)
