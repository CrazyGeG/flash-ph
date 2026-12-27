"""Čech H0 and H1 on the sorted neighbour lists of a graph.

The rules are those of ``cech.py``. All pairs with a value below a limit are edges of
the graph. Everything that an edge or triangle with a smaller value needs to see are
common neighbours in it:

1. One near neighbour rules out most edges as longest edge of a needed triangle.
2. For the others, a search among the common neighbours gives an inner point, the
   needed triangles, and points that make other triangles redundant.
3. As in ``rips_h1.py``, the boundaries of the needed triangles become sums of
   critical edges, which are then paired with the triangles.

The limit starts small. Suppose that no H1 class is left at the limit, and that every
later critical edge joins two components. All other later edges enter together with
a triangle, so no class ever starts again, and only these edges still change H0.
If classes are left, for example around outliers, ``cech_late.py`` searches the triangles
that end them without lists. If that would take too long, a larger graph follows.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor
import triton

from flash_ph import edges
from flash_ph._h1_pairs import killing_triangles
from flash_ph.boruvka import spanning_forest
from flash_ph.cech import _MARGIN, _ball_values
from flash_ph.cech_late import MAX_AXES, Late, coordinate_error
from flash_ph.edges import pair_squares
from flash_ph.kernels import cech_graph as kernels
from flash_ph.rips_graph import Graph, build
from flash_ph.rips_h1 import _boundaries, _substitute

# Lanes of the search among common neighbours.
_WIDTHS = (32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384)
# Points tried as fourth points before each third point decides its own triangle.
_CENTRAL = 3
# Most edges of a graph. Larger ones are left to the searches without lists.
_MAX_EDGES = 1 << 25
# Pairs from which a graph with a part of them is tried first, and its edges per point.
# If a graph of all would be too large, the next one has more of them.
_TRIAL = 1 << 20
_FIRST = 24
_PART = 128
# Most pairs whose late triangles are searched without lists, and the number of edges
# in a graph of all pairs that take as long as one of them.
_OWNERS = 1 << 22
_OWNER_COST = 64
# Points in the sample that predicts when long classes die.
_SAMPLE = 512
# Squares that differ by more than this factor need separate scales in float32.
_BAND = 2.0 ** -90
_FAR = 2.0 ** 60


def _graph(points: Tensor, limit: float) -> Graph | None:
    """Graph of the pairs with a squared length below ``limit``, None if it is too large.

    Its ``length`` holds these squares in float64.
    """
    try:
        # A little farther, since the sums there are rounded differently.
        tiles, *_ = edges.near_tiles(points, math.sqrt(limit) * (1 + 1e-12), _MAX_EDGES)
    except (MemoryError, OverflowError):
        return None
    return build(tiles, points, lambda i, j: pair_squares(points, i, j, limit))


def _launches(rows: Tensor):
    """Yield (width, order): the positions of rows, by the number of lanes they need."""
    widths = torch.tensor(_WIDTHS, dtype=torch.int32, device=rows.device)
    kind = torch.searchsorted(widths, rows[:, 3].contiguous()).to(torch.uint8)
    kind, order = kind.sort(stable=True)
    kinds = torch.arange(len(_WIDTHS), dtype=torch.uint8, device=rows.device)
    stops = torch.searchsorted(kind, kinds, right=True).tolist()
    for width, begin, end in zip(_WIDTHS, [0] + stops, stops):
        if begin < end:
            yield width, order[begin:end]


def _settle(graph: Graph, faces: Tensor, begin: int, end: int, limit: float) -> Tensor:
    """Fill ``faces`` for edges ``begin`` to ``end`` and return their needed triangles.

    Triangles are rows of edges, the longest one first. A few may not be needed, or
    have the value of the limit.
    """
    device, squares = faces.device, graph.length
    d, count = graph.points.shape[1], end - begin
    longest = math.sqrt(float(squares[end - 1]))
    scale = 4.0 ** -math.frexp(longest)[1]
    scaled = squares.new_full((len(graph.order),), _FAR, dtype=torch.float32)
    scaled[:len(squares)] = (squares * scale).clamp_max(_FAR)
    cut = min(limit * scale, _FAR)
    lookup, flags = graph.lookup(), dict(LOOKUP=len(graph.table) > 0)

    x, *_ = edges.screened(graph.points, longest)
    if d <= MAX_AXES and x.dtype == torch.float32:
        rows = graph.order.new_empty((count, 4))
        found = torch.zeros(1, dtype=torch.int64, device=device)
        kernels.nearby_witnesses[(graph.n,)](
            x, scaled, graph.near, graph.near_rank, *lookup, faces, rows, found, count,
            graph.n, d, begin, end, cut, coordinate_error(d), num_warps=1, **flags)
        rows = rows[:int(found)]
    else:
        rank = graph.order
        rows = graph.rows(((rank >= begin) & (rank < end)).nonzero()[:, 0])

    near_square, by_vertex = scaled[graph.near_rank], scaled[graph.rank]
    launches = list(_launches(rows))
    capacity = max(1 << 16, len(rows))
    while True:
        found = torch.zeros(1, dtype=torch.int64, device=device)
        out = torch.empty((capacity, 3), dtype=torch.int32, device=device)
        for width, order in launches:
            kernels.lens[(len(order),)](
                order, rows, scaled, graph.near, graph.near_rank, near_square, by_vertex,
                *lookup, faces, found, out, capacity, cut, WIDTH=width, CENTRAL=_CENTRAL,
                num_warps=min(32, max(1, width // 64)), **flags)
        size = int(found)
        if size <= capacity:
            break
        capacity = size

    unclear = (faces[begin:end, 0] == -3).nonzero()[:, 0] + begin
    if len(unclear):
        rows = graph.rows(graph.place[unclear])
        margin = torch.tensor([_MARGIN], dtype=torch.float64, device=device)
        for width, order in _launches(rows):
            kernels.exact_inner[(len(order),)](
                order, rows, squares, graph.near, graph.near_rank, *lookup, faces, margin,
                WIDTH=width, num_warps=min(32, max(1, width // 64)), **flags)
    return out[:size]


def _needed(graph: Graph, limit: float, rows: int) -> tuple[Tensor, Tensor, Tensor]:
    """Gradient of all edges, and the needed triangles with their values, ascending.

    Row e of the gradient has the edges from the ends of e to a point inside its ball,
    or -1 for a critical edge. The table gets ``rows`` rows, and those after the edges
    are left empty.
    """
    squares = graph.length
    faces = graph.order.new_empty((rows, 2))
    parts, end = [graph.order.new_empty((0, 3))], len(squares)
    while end:
        # Nearly always all edges at once. Much shorter ones would underflow.
        begin = int(torch.searchsorted(squares, float(squares[end - 1]) * _BAND, right=True))
        parts.append(_settle(graph, faces, begin, end, limit))
        end = begin
    triangles = torch.cat(parts)
    triangles = triangles[(triangles[:, 0].long() << 32 | triangles[:, 1]).argsort()]
    # Ranks break ties, so each triangle comes from exactly one longest edge.
    triangles = triangles[triangles[:, 2] < triangles[:, 0]]
    sides = squares[triangles.T]
    ball = _ball_values(*sides)
    keep = (sides[1] + sides[2] >= sides[0] * (1 - _MARGIN)) & (ball < limit)
    ball, order = ball[keep].sort(stable=True)
    return faces, triangles[keep][order], ball


class _Lengths:
    """Estimated numbers of pairs below squared lengths, from a sample of the pairs."""

    def __init__(self, points: Tensor, cutoff: float):
        n, device = len(points), points.device
        generator = torch.Generator(device).manual_seed(0)
        i, j = torch.randint(n, (2, 1 << 18), dtype=torch.int32, device=device,
                             generator=generator)
        squares = pair_squares(points, i[i != j], j[i != j], cutoff).sort().values
        self.share = len(squares) / (n * (n - 1) / 2)
        self.squares, self.cutoff = squares[squares < math.inf], cutoff
        self.every = len(self.squares) / self.share

    def count(self, square: float) -> float:
        return int(torch.searchsorted(self.squares, square)) / self.share

    def quantile(self, count: float) -> float:
        """A limit with about ``count`` pairs below it, more if many lengths are equal."""
        index = int(count * self.share)
        if index >= len(self.squares):
            return self.cutoff
        return min(float(self.squares[index]) * (1 + 1e-12), self.cutoff)


def _first_limit(late: Late) -> tuple[float, Tensor, Tensor, _Lengths]:
    """Limit of the first graph, all critical pairs from there on, and their squares."""
    n, cutoff, lengths = late.n, late.cutoff, _Lengths(late.points, late.cutoff)
    none = torch.empty((0, 2), dtype=torch.int32, device=late.points.device)
    whole = cutoff, none, none.new_empty(0, dtype=torch.float64), lengths
    every, first = lengths.every, _FIRST * n
    start = lengths.quantile(first)
    if every <= max(_TRIAL, 8 * first) or start == cutoff:
        return whole
    graph = _graph(late.points, start)
    found = late.open_pairs(graph, start) if graph else None
    # With many such pairs, critical ones are likely up to the greatest lengths.
    if not found or 16 * len(found[0]) > every:
        return whole
    pairs, square = found
    # The last classes tend to die soon after the last critical edge. A few very long
    # ones often join outliers or distant clusters.
    few = n // 64 + 1
    critical, begin, size = none.new_empty(0, dtype=torch.int64), len(pairs), 1 << 13
    while begin and len(critical) < few:
        begin, end, size = max(0, begin - size), begin, 4 * size
        part = late.inner_points(pairs[begin:end], stop=True) < 0
        critical = torch.cat((part.nonzero()[:, 0] + begin, critical))
    last, most = (
        max(first, 1.25 * lengths.count(float(square[critical[-k]]))
            if k <= len(critical) else 0) for k in (1, few))
    count = last if last <= 4 * most else most
    if 2 * count > every:
        if every <= _MAX_EDGES:
            return whole
        # Such a graph is too large, so more has to be done without lists.
        count = _PART * n
    limit = max(start, lengths.quantile(min(count, _MAX_EDGES // 2)))
    after = int(torch.searchsorted(square, limit))
    if after < begin:
        part = late.inner_points(pairs[after:begin], stop=True) < 0
        critical = torch.cat((part.nonzero()[:, 0] + after, critical))
    critical = critical[critical >= after]
    return limit, pairs[critical], square[critical], lengths


def _last_death(points: Tensor, cutoff: float) -> float:
    """All H1 classes that a sample of the points shows are dead below this value.

    A cycle that bounds in the sample also bounds in the whole cloud, as in
    ``rips_h1._last_death``. Zero without a sample, or if one of its classes lives on.
    """
    if len(points) < 4 * _SAMPLE:
        return 0.0
    generator = torch.Generator(points.device).manual_seed(0)
    some = torch.randperm(len(points), device=points.device, generator=generator)
    found = graph_diagrams(points[some[:_SAMPLE]], cutoff)
    if not found or not len(found[1]):
        return 0.0
    last = float(found[1][:, 1].max())
    return last * (1 + 1e-9) if last < math.inf else 0.0


def _beyond(graph: Graph, limit: float, late: Late, tail: Tensor):
    """Needed triangles with values from ``limit`` on, or None if that takes too long.

    Their longest edges have at least 3/4 of that value. If near neighbours leave only
    few such pairs open, scans of the points are faster than a larger graph.

    ``tail`` are the critical pairs from ``limit`` on. Returns the boundaries as keys
    ``triangle << 32 | edge`` and the values of the triangles, ascending. Edges of the
    graph have their rank there, and pair k of ``tail`` has the number of edges plus k.
    """
    n, E = graph.n, len(graph.length)
    found = late.open_pairs(graph, limit * (0.75 - 1e-9), owner=True)
    every = n * (n - 1) // 2
    if not found or len(found[0]) > _OWNERS or (
            every <= _MAX_EDGES and _OWNER_COST * len(found[0]) > every):
        return None
    corners, ball = late.triangles(found[0])
    corners, ball = corners[ball >= limit], ball[ball >= limit]

    # Replace edges from the limit on by shorter ones until only critical ones are left.
    p, q, r = corners.T.contiguous()
    pair = torch.cat((late.keys(p, q), late.keys(p, r), late.keys(q, r)))
    row = torch.arange(len(ball), device=ball.device).repeat(3)
    known, number = late.keys(*tail.T).sort()
    done = [row[:0]]
    while len(pair):
        i, j = (pair // n).int(), (pair % n).int()
        rank = torch.empty_like(i)
        kernels.pair_ranks[(triton.cdiv(len(i), 128),)](
            i, j, rank, *graph.lookup(), len(i), E, BLOCK=128, LOOKUP=len(graph.table) > 0)
        hit = rank >= 0
        done.append(row[hit] << 32 | rank[hit])
        row, pair = row[~hit], pair[~hit]
        if len(known):
            at = torch.searchsorted(known, pair).clamp_max(len(known) - 1)
            hit = known[at] == pair
            done.append(row[hit] << 32 | (E + number[at[hit]]))
            row, pair = row[~hit], pair[~hit]
        if not len(pair):
            break
        edge, back = pair.unique(return_inverse=True)
        i, j = (edge // n).int(), (edge % n).int()
        m = late.inner_points(torch.stack((i, j), 1))
        if (m < 0).any():
            raise RuntimeError("Čech gradient is inconsistent, please report this input")
        row = row.repeat(2)
        pair = torch.cat((late.keys(i, m)[back], late.keys(j, m)[back]))
    return torch.cat(done), ball


def graph_diagrams(points: Tensor, cutoff: float) -> tuple[Tensor, Tensor] | None:
    """H0 deaths, ascending, and unsorted H1 of distinct points, as float64 squares.

    ``cutoff`` and the results are squared diameters. Returns None if a graph would
    get too large, or if a pair has too many closer neighbours at both ends.
    """
    n = len(points)
    points = points[edges.spatial_order(points)].contiguous()
    late = Late(points, cutoff)
    limit, tail, tail_square, lengths = _first_limit(late)
    while True:
        graph = _graph(points, limit)
        if graph is None or graph.degree > _WIDTHS[-1]:
            return None
        # Edges have their rank as number, and the critical pairs in ``tail`` follow.
        E = len(graph.length)
        nothing = E + len(tail)
        faces, triangles, ball = _needed(graph, limit, nothing + 1)
        critical = (faces[:E, 0] < 0).nonzero()[:, 0]
        square = torch.cat((graph.length[critical], tail_square))
        joins = spanning_forest(*torch.cat((graph.ends(critical), tail)).T.contiguous(), n)
        starts = torch.ones_like(square, dtype=torch.bool)
        starts[joins] = False
        births = torch.cat((critical, torch.arange(E, nothing, device=points.device)))[starts]
        birth = square[starts]

        # Births stand for themselves, and the last row for a sum without terms.
        faces[critical] = nothing
        faces[E:] = nothing
        faces[births, 0] = births.int()
        boundary = torch.cat((births[:0], *_boundaries(faces, triangles, 0)))
        killer = killing_triangles(births, boundary, nothing + 1, len(ball))
        if limit == cutoff or (killer >= 0).all():
            break
        beyond = _beyond(graph, limit, late, tail)
        if beyond:
            more = _substitute(faces, (len(ball) << 32) + beyond[0], math.inf)
            boundary, ball = torch.cat((boundary, more)), torch.cat((ball, beyond[1]))
            killer = killing_triangles(births, boundary, nothing + 1, len(ball))
            break
        # Classes that started long ago may live long. Others die soon.
        count = 4 * lengths.count(limit)
        if births[-1] >= E:
            count = max(count, 1.25 * lengths.count(float(birth[-1])))
        left = birth[(killer < 0) & (births < E)]
        long = len(left) and float(left[-1]) < limit / 4
        longer = max(lengths.quantile(count), _last_death(points, cutoff) if long else 0.0)
        limit = longer if limit < longer < lengths.quantile(0.9 * lengths.every) else cutoff
        keep = tail_square >= limit
        tail, tail_square = tail[keep], tail_square[keep]
    death = torch.full_like(birth, torch.inf)
    dies = killer >= 0
    death[dies] = ball[killer[dies]]
    return square[joins], torch.stack((birth, death), dim=1)
