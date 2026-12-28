"""H0 and H1 of a Rips or Čech filtration on CUDA from a part of its edges.

An edge is critical if it joins two components or starts an H1 class. Every other edge pq comes
with a triangle pqs of the same value, where s is a witness, and the path ps + sq can
replace pq in later boundaries. Few triangles are needed besides these. Then:

1. All pairs below a limit become edges of a graph with sorted neighbour lists. A
   search per edge finds a witness and the needed triangles (``rips_h1.py``, ``cech.py``).
2. Replacing edges by paths turns the boundary of a needed triangle into a sum of
   births. This is the gradient flow of a discrete Morse function.
3. The small matrix of births and triangles gives the pairs (``_h1_pairs.py``).

The limit starts small. Suppose that no H1 class is left at the limit, and that every
later critical edge joins two components. All other later edges come with a triangle, so
no class ever starts again, and only these edges still change H0. If classes are left,
for example around outliers, ``late.py`` searches the triangles that end them without
lists. If that would take too long, a larger graph follows.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import Tensor

from flash_ph import edges
from flash_ph._h1_pairs import LOW, cancel_pairs, killing_triangles
from flash_ph.boruvka import spanning_forest
from flash_ph.edges import pair_squares
from flash_ph.graph import Graph, build
from flash_ph.kernels import gradient as kernels
from flash_ph.late import Late, TooMany, emit

# Pairs from which a graph with a part of them is tried first, and the edges of that
# graph, in all and per point. With more than ``_LARGE`` pairs, a graph of all is avoided
# as long as possible, and the next one has ``_PART`` edges per point.
_TRIAL = 3 << 19
_FIRST = 1 << 18, 24
_PART = 128
_LARGE = 1 << 25
# Memory of a graph and its search, in bytes per edge, with room to spare, and the share of
# the free memory that the largest graph may take.
_BYTES = 200
_SHARE = 0.7
# Fewer points than that are no problem together with a distant one.
_MOST_FAR = 64
# Points in the sample that predicts when long classes die. With few points, a short search
# for late triangles comes first, which may take this many blocks.
_SAMPLE = 512
_FEW = 1 << 14
_QUICK = 1 << 21
# Fewest late triangles in the first part whose boundaries are computed.
_SOME = 1 << 12
# Entries for one triangle in the program that computes boundaries, a power of two from 4 on,
# and those held at once if triangles need more.
_SLOTS = 32
_MAX_ENTRIES = 1 << 27


class Search(NamedTuple):
    """Result for the edges of a graph.

    Row e of ``faces`` has the edges from the ends of e to a witness, or -1 for a critical
    edge. The needed triangles are rows of edges, the longest one first, with ascending
    values.
    """
    faces: Tensor
    triangles: Tensor
    value: Tensor


def boundaries(faces: Tensor, triangles: Tensor) -> Tensor:
    """Births in the boundaries of triangles, as keys ``row << 32 | birth``.

    In ``faces``, births stand for themselves, and the last row for a sum without terms.
    """
    nothing, T = len(faces) - 1, len(triangles)
    key = emit(lambda *out: T and kernels.births_in_boundaries[(T,)](
        faces, triangles, *out, nothing, SLOTS=_SLOTS, num_warps=1),
        1, faces.device, max(1 << 12, 8 * T), torch.int64)[:, 0]
    # Rows that are too long have a key with ``nothing`` instead.
    lost = (key & LOW) == nothing
    if not lost.any():
        return key
    done, left = [key[~lost]], key[lost] >> 32
    todo = [(0, len(left))]
    while todo:
        begin, end = todo.pop()
        row = left[begin:end]
        part = triangles[row]
        edge = torch.cat((faces[part[:, 0].long()], part[:, 1:]), dim=1)
        # Several triangles that need too many entries at once are split.
        most = _MAX_ENTRIES // 8 if end - begin > 1 else math.inf
        key = _flow(faces, (row[:, None] << 32 | edge).flatten(), most)
        if key is None:
            middle = (begin + end) // 2
            todo += [(begin, middle), (middle, end)]
        else:
            done.append(key)
    return torch.cat(done)


def _flow(faces: Tensor, key: Tensor, most: float = math.inf) -> Tensor | None:
    """Replace the edges in keys ``row << 32 | edge`` until only births are left."""
    nothing = len(faces) - 1
    key = cancel_pairs(key[(key & LOW) != nothing])
    while len(key):
        edge = key & LOW
        if (faces[edge, 0] == edge).all():
            break
        if len(key) > most:
            return None
        # Several steps at once save sorts, which matters if there are few keys.
        after = edge
        for _ in range(min(6, max(3, 20 - len(key).bit_length()))):
            after = faces[after.long()].flatten(1)
        key = cancel_pairs(((key - edge)[:, None] + after)[after != nothing])
    return key


def _room(points: Tensor) -> int:
    """Most edges of a graph that fit into memory."""
    return min((1 << 30) - 1, edges.free_bytes(points.device) // _BYTES)


def _tiles(points: Tensor, limit: float) -> edges.Tiles:
    """Tiles that mark all pairs with a squared length below ``limit``, and few others."""
    most = _room(points) if len(points) ** 2 // 2 > _LARGE else _LARGE
    return edges.near_tiles(points, limit, most)[0]


def _graph(kind, points: Tensor, limit: float) -> Graph:
    """Graph of the pairs with a squared length below ``limit``."""
    return build(_tiles(points, limit), points, lambda i, j: kind.lengths(points, i, j, limit))


class _Lengths:
    """Estimated numbers of pairs below squared lengths, from a sample of the pairs."""

    def __init__(self, points: Tensor, cutoff: float):
        n = len(points)
        generator = torch.Generator(points.device).manual_seed(0)
        pair = torch.randint(n * (n - 1), (1 << 18,), device=points.device, generator=generator)
        i, j = pair // (n - 1), pair % (n - 1)
        j += j >= i
        self.squares = pair_squares(points, i.int(), j.int(), cutoff).sort().values
        self.share, self.cutoff = len(pair) / (n * (n - 1) / 2), cutoff
        self.found = int(torch.searchsorted(self.squares, math.inf))
        self.every = self.found / self.share

    def count(self, square: float) -> float:
        return int(torch.searchsorted(self.squares, square)) / self.share

    def quantile(self, count: float) -> float:
        """A limit with about ``count`` pairs below it, more if many lengths are equal."""
        if count * self.share >= self.found:
            return self.cutoff
        index = int(count * self.share)
        return min(float(self.squares[index]) * (1 + 1e-12), self.cutoff)


def _first_limit(late: Late):
    """Limit of the first graph, all critical pairs from there on, and their squares.

    Also returns the sample of lengths, and the graph if there is one with this limit.
    """
    n, cutoff = late.n, late.cutoff
    none = torch.empty((0, 2), dtype=torch.int32, device=late.points.device)
    whole = cutoff, none, none.new_empty(0, dtype=torch.float64), None, None
    if n * (n - 1) // 2 <= _TRIAL or not late.usable:
        return whole
    lengths, first = _Lengths(late.points, cutoff), max(_FIRST[0], _FIRST[1] * n)
    every, start = lengths.every, lengths.quantile(first)
    if every <= 8 * first or start == cutoff:
        return whole
    graph = _graph(late.kind, late.points, start)
    try:
        # With many such pairs, critical ones are likely up to the greatest lengths.
        pairs, square = map(torch.cat, zip(*late.open_pairs(graph, start, int(every) // 16)))
    except TooMany:
        return whole
    square, order = square.sort(stable=True)
    pairs = pairs[order]
    # The last classes tend to die soon after the last critical edge. A few very long
    # ones often join outliers or distant clusters.
    few = n // 64 + 1
    critical, begin, size = none.new_empty(0, dtype=torch.int64), len(pairs), 1 << 13
    while begin and len(critical) < few:
        begin, end, size = max(0, begin - size), begin, 4 * size
        part = late.witnesses(pairs[begin:end], stop=True) < 0
        critical = torch.cat((part.nonzero()[:, 0] + begin, critical))

    def edges_past(k):
        """Edges of a graph that reaches a little beyond the k-th last critical pair."""
        if k > len(critical):
            return first
        return max(first, late.kind.further * lengths.count(float(square[critical[-k]])))

    # It has all critical pairs, unless leaving out the last ``few`` makes it much smaller.
    count = edges_past(1) if edges_past(1) <= 4 * edges_past(few) else edges_past(few)
    if 2 * count > every:
        # If a graph of all is too large, more has to be done without lists.
        if every <= _LARGE:
            return whole
        count = _PART * n
    limit = max(start, lengths.quantile(min(count, _LARGE // 2)))
    # The first graph will do if this one would have few more edges.
    if lengths.count(limit) < 1.25 * lengths.count(start):
        limit = start
    after = int(torch.searchsorted(square, limit))
    if after < begin:
        part = late.witnesses(pairs[after:begin], stop=True) < 0
        critical = torch.cat((part.nonzero()[:, 0] + after, critical))
    critical = critical[critical >= after]
    return limit, pairs[critical], square[critical], lengths, graph if limit == start else None


def last_death(kind, points: Tensor, cutoff: float, bars) -> float:
    """All classes that a sample of the points shows are dead below this square.

    ``bars`` gives merge lengths and the bars of each dimension. Only the last one counts.

    A cycle through points of the sample that bounds there also bounds in the whole
    cloud. So this is a bound for its class, and a good guess for others. Zero without a
    sample, or if one of its classes lives on.
    """
    if len(points) < 2 * _SAMPLE:
        return 0.0
    generator = torch.Generator(points.device).manual_seed(0)
    some = torch.randperm(len(points), device=points.device, generator=generator)
    some = some[:_SAMPLE].sort().values
    last = bars(Late(kind, points[some], cutoff))[-1][:, 1]
    if not len(last) or last.isinf().any():
        return 0.0
    # Above all triangles of this value, which may have been rounded.
    last = last.max()
    return kind.square(float(torch.nextafter(last, last.new_tensor(math.inf))))


def _beyond(graph: Graph, limit: float, late: Late, most: float, search=None):
    """Needed triangles with values from ``limit`` on, or None if that takes too long.

    A ``search`` on listed pairs may replace ``late_triangles``. The longest edges have at least 3/4 of that value for Čech, and all of it for Rips.
    The points near each such pair that near neighbours leave are scanned, in all at most
    ``most`` blocks of them. Returns the corners and the values, ascending.
    """
    parts = (late.kind.settle(late, pairs) for pairs, _ in late.open_pairs(
        graph, limit * late.kind.shortest, most / 16, owner=True))
    try:
        if most < math.inf:
            parts = list(parts)
            if sum(map(late.work, parts)) > most:
                return None
        corners, square = map(torch.cat, zip(*(
            (search or late.kind.late_triangles)(late, pairs) for pairs in parts)))
    except TooMany:
        return None
    keep = square >= limit
    square, order = square[keep].sort(stable=True)
    value = late.kind.value(square)
    if value.isinf().any():
        raise OverflowError("some values of the diagrams exceed float32")
    return corners[keep][order], value


def _late_boundaries(
    late: Late, graph: Graph, tail: Tensor, faces: Tensor, corners: Tensor,
) -> Tensor:
    """Births in the boundaries of late triangles, given by their corners.

    In ``faces``, pair k of ``tail`` follows the edges of the graph. Other pairs get rows
    there as well, with the edges to a witness, which are shorter.
    """
    n, E, nothing = graph.n, len(graph.length), len(faces) - 1
    known, order = late.keys(*tail.T).sort()
    p, q, r = corners.T.contiguous()
    pair = torch.cat((late.keys(p, q), late.keys(p, r), late.keys(q, r)))
    rows, last = [], nothing
    while len(pair):
        pair, back = pair.unique(return_inverse=True)
        i, j = (pair // n).int(), (pair % n).int()
        number = graph.ranks(i, j)
        if len(tail):
            at = torch.searchsorted(known, pair).clamp_max(len(tail) - 1)
            number = torch.where((number < 0) & (known[at] == pair), E + order[at], number)
        new = (number < 0).nonzero()[:, 0]
        number[new] = torch.arange(last, last + len(new), device=pair.device).to(number.dtype)
        last += len(new)
        if last >= 1 << 31:
            raise TooMany
        rows.append(number[back].int())
        i, j = i[new], j[new]
        m = late.witnesses(torch.stack((i, j), 1)) if len(new) else i
        if (m < 0).any():
            raise RuntimeError("H1 gradient is inconsistent, please report this input")
        pair = torch.cat((late.keys(i, m), late.keys(j, m)))
    if not rows:
        return pair
    more = [row.view(2, -1).T for row in rows[1:]]
    faces = torch.cat((torch.where(faces == nothing, last, faces)[:-1], *more,
                       faces.new_full((1, 2), last)))
    return boundaries(faces, rows[0].view(3, -1).T.contiguous())


class Pairs(NamedTuple):
    """Pairs of births and triangles so far.

    ``merges`` has the values at which components merge. Births have the numbers ``births``
    in ``faces`` and the values ``birth``. The triangles have ascending ``value``, their
    boundaries as keys, and ``killer`` tells which one ends each class, or -1.
    """
    merges: Tensor
    faces: Tensor
    births: Tensor
    birth: Tensor
    boundary: Tensor
    value: Tensor
    killer: Tensor

    def add(self, late: Late, graph: Graph, tail: Tensor, corners: Tensor, value: Tensor) -> Pairs:
        """The same with later triangles, given by their corners.

        Those after the end of the last class do not matter. On a circle they are many.
        """
        pairs, begin, size = self, 0, _SOME + 4 * int((self.killer < 0).sum())
        while begin < len(value) and not pairs.done():
            part = slice(begin, begin + size)
            boundary = torch.cat((pairs.boundary, (len(pairs.value) << 32) + _late_boundaries(
                late, graph, tail, self.faces, corners[part])))
            total = torch.cat((pairs.value, value[part]))
            killer = killing_triangles(self.births, boundary, len(self.faces), len(total))
            pairs = pairs._replace(boundary=boundary, value=total, killer=killer)
            begin, size = begin + size, 4 * size
        return pairs

    def done(self) -> bool:
        return bool((self.killer >= 0).all())


def pair_edges(graph: Graph, tail: Tensor, later: Tensor, search: Search) -> Pairs:
    """Pairs from the search in a graph.

    Critical edges beyond the graph have their ends in ``tail`` and values in ``later``.
    Their numbers follow the ranks of the edges. In ``search.faces``, births get their own
    number, and critical edges that join components no longer lead anywhere.
    """
    E, device = len(graph.length), tail.device
    nothing = E + len(tail)
    faces, triangles, value = search
    critical = (faces[:E, 0] < 0).nonzero()[:, 0]
    size = torch.cat((graph.length[critical], later))
    joins = spanning_forest(*torch.cat((graph.ends(critical), tail)).T.contiguous(), graph.n)
    starts = torch.ones_like(size, dtype=torch.bool)
    starts[joins] = False
    births = torch.cat((critical, torch.arange(E, nothing, device=device)))[starts]

    # Births stand for themselves, and the last row for a sum without terms.
    faces[critical] = nothing
    faces[E:] = nothing
    faces[births, 0] = births.int()
    boundary = boundaries(faces, triangles)
    killer = killing_triangles(births, boundary, nothing + 1, len(value))
    return Pairs(size[joins], faces, births, size[starts], boundary, value, killer)


def _extend(
    pairs: Pairs, graph: Graph, begin: float, stops: tuple, late: Late, tail: Tensor, most: float,
) -> Pairs | None:
    """Add the late triangles up to each of ``stops`` in turn, until no class is left.

    None if that takes more than ``most`` blocks of points.
    """
    for stop in stops:
        beyond = _beyond(graph, begin, late.until(stop), most)
        if not beyond:
            return None
        pairs, begin = pairs.add(late, graph, tail, *beyond), stop
        if pairs.done():
            break
    return pairs


def blocks_for(E: float, n: int) -> float:
    """Blocks of points that a scan reads in the time that a graph with E edges takes.

    An edge takes as long as one block, and more if points have many neighbours.
    """
    return min(E * (1 + E / n / 200), 1 << 30)


def _plan(late: Late, pairs: Pairs, E: int, limit: float, lengths: _Lengths):
    """What to do if classes are left at the limit of a graph with E edges.

    Returns the squares up to which later triangles are searched, one after the other, how
    many blocks of points that may read, and the limit of the next graph if it needs more.
    Without memory for a larger graph, the search has no bound and that limit is None.
    """
    kind, n, cutoff = late.kind, late.n, late.cutoff
    # Most classes die soon after the last one started.
    count = 4 * lengths.count(limit)
    if pairs.births[-1] >= E:
        count = max(count, kind.further * lengths.count(kind.square(float(pairs.birth[-1]))))
    longer = lengths.quantile(count)
    # A sample may tell when those die that started long ago. Later triangles do not matter.
    guess = last_death(kind, late.points, cutoff, h0_h1)
    left = pairs.birth[(pairs.killer < 0) & (pairs.births < E)]
    if len(left) and kind.square(float(left[-1])) < limit / 4:
        longer = max(longer, guess)
    stops = (guess, cutoff) if limit < guess < cutoff else (cutoff,)
    room = _SHARE * _room(late.points) if n * n // 2 > _LARGE else math.inf
    largest = lengths.quantile(room)
    if limit >= largest:
        return stops, math.inf, None
    most = blocks_for(min(lengths.count(longer), room), n)
    if not limit < longer < lengths.quantile(0.9 * lengths.every):
        longer = cutoff
    return stops, most, min(longer, largest)


def h0_h1(late: Late) -> tuple[Tensor, Tensor]:
    """Values at which components merge, ascending, and the unsorted H1 bars.

    ``late`` has the points and the cutoff, and searches pairs that a graph leaves out.
    ``late.kind`` has the rules of the filtration:

    - ``value`` of an edge from its square, back with ``square``, and the values of listed
      pairs with ``lengths``, infinite from a square on,
    - ``search`` for the edges of a graph, which returns a ``Search``,
    - ``late_triangles``, ``settle`` and ``is_witness`` for pairs of points,
    - for ``late.py``: whether witnesses are the points of the ``lune``, closer to both ends
      of a pair than these are to each other, or else of its ball, the largest ``wide`` in
      ``kernels/late.py`` as ``most``, and whether the cutoff makes it smaller, ``capped``,
    - ``further``, how many more edges than up to the last critical one end all classes,
    - ``shortest``, the least square of the longest edge of a triangle by its value.
    """
    kind, cutoff = late.kind, late.cutoff
    limit, tail, tail_square, lengths, graph = _first_limit(late)
    while True:
        graph = graph or _graph(kind, late.points, limit)
        E = len(graph.length)
        pairs = pair_edges(graph, tail, kind.value(tail_square),
                           kind.search(graph, limit, E + len(tail) + 1))
        if limit == cutoff or pairs.done():
            break
        # Few points get a short search for the triangles that end the other classes first.
        found = late.n <= _FEW and _extend(pairs, graph, limit, (cutoff,), late, tail, _QUICK)
        if not found:
            stops, most, longer = _plan(late, pairs, E, limit, lengths)
            found = _extend(pairs, graph, limit, stops, late, tail, most)
        if found:
            pairs = found
            break
        if longer is None:
            raise MemoryError("Exact H1 needs too many edges, please set a smaller cutoff")
        limit, graph, pairs = longer, None, None
        keep = tail_square >= limit
        tail, tail_square = tail[keep], tail_square[keep]
    return pairs.merges, intervals(pairs.birth, pairs.killer, pairs.value)


def intervals(birth: Tensor, killer: Tensor, value: Tensor) -> Tensor:
    """Bars for given births, with infinite death where the killer is -1."""
    death = torch.full_like(birth, torch.inf)
    dies = killer >= 0
    death[dies] = value[killer[dies]]
    return torch.stack((birth, death), dim=1)


def _h0(late: Late) -> Tensor:
    """Values at which components merge, ascending."""
    points, n, kind = late.points, late.n, late.kind

    def below(limit):
        """The pairs with squares below a limit in ascending order, and their values."""
        i, j = edges.tile_pairs(_tiles(points, limit))
        square, order = pair_squares(points, i, j, limit).sort(stable=True)
        order = order[square < math.inf]
        return torch.stack((i, j), 1)[order], kind.value(square[:len(order)])

    def merges(ends, value):
        return value[spanning_forest(*ends.T.contiguous(), n)]

    if n * (n - 1) // 2 > _TRIAL:
        # If the shortest pairs connect all points, no other one matters.
        limit = _Lengths(points, late.cutoff).quantile(max(_FIRST[0], _FIRST[1] * n))
        found = merges(*below(limit))
        if limit == late.cutoff or len(found) == n - 1:
            return found
    limit, tail, square, _, graph = _first_limit(late)
    if graph is None:
        ends, value = below(limit)
    else:
        # Already sorted, and marked pairs from the limit on have no length.
        ends, value = graph.ends(slice(len(graph.length))), graph.length
    return merges(torch.cat((ends, tail)), torch.cat((value, kind.value(square))))


def _outlier(kind, points: Tensor) -> tuple[Tensor, Tensor] | None:
    """The other points, and the value at which a very distant one joins them.

    Let all points but one be within b of a point c, and that one at distance a > 3b. The others
    form a simplex before any edge to it. In a Rips filtration, its link is then always a
    simplex, too, so it only changes H0. In a Čech filtration, all simplices with it have
    diameters from a - b to a + 2b, and it only changes H0 if these have the same radius
    in float32.
    """
    # Promote before subtracting. Opposite finite float32 coordinates can
    # otherwise make a finite distance infinite and fake an isolated point.
    centre = points[:3].median(0).values.double()
    distance = torch.linalg.vector_norm(points - centre, dim=1, dtype=torch.float64)
    (a, b), (far, _) = distance.topk(2)
    if not a > 5 * b:
        return None
    others = torch.arange(len(points), device=points.device, dtype=torch.int32)
    others = others[others != far]
    square = pair_squares(points, others.new_full(others.shape, int(far)), others)
    last = (square.amax().sqrt() + 3 * b) ** 2 * (1 + 1e-12)
    if not kind.lune and kind.unit(last) > kind.unit(square.amin()):
        return None
    return points[others], kind.unit(kind.value(square.amin(0, keepdim=True)))


def diagrams(kind, points: Tensor, cutoff: float, max_dim: int = 1) -> list[Tensor]:
    """Sorted diagrams, keeping only bars of positive length above H0.

    ``cutoff`` is the square of a length.
    """
    n = len(points)
    # Repeated points only add bars of length zero, but would give very many simplices.
    # Otherwise the points keep their order.
    distinct = points.unique(dim=0) if cutoff else points
    points = distinct if len(distinct) < n else points
    h0 = points.new_zeros((n, 2))
    h0[:, 1] = torch.inf
    repeats = n - len(points)
    h0[:repeats, 1] = 0
    if n - repeats < 2 or not cutoff:
        return [h0] + [h0[:0].clone() for _ in range(max_dim)]
    # All squared values are below twice that of the diagonal of a box around the points.
    if cutoff < math.inf and cutoff > 4 * float(
            (points.amax(0).double() - points.amin(0)).square().sum()):
        cutoff = math.inf
    far = []
    while cutoff == math.inf and len(points) > _MOST_FAR and (found := _outlier(kind, points)):
        points, value = found
        far.insert(0, value)
    # Axes on which all points agree add nothing to the lengths.
    points = points[:, (points != points[0]).any(0)].contiguous()
    if len(points) ** 2 // 2 > _TRIAL:
        points = points[edges.spatial_order(points)].contiguous()
    late = Late(kind, points, cutoff)
    try:
        if max_dim == 2:
            from flash_ph.h2 import h0_h1_h2

            merges, *found = h0_h1_h2(late)
        elif max_dim:
            merges, *found = h0_h1(late)
        else:
            merges, found = _h0(late), []
    except torch.cuda.OutOfMemoryError as error:
        raise MemoryError("The diagrams need more memory, please set a smaller cutoff") from error
    merges = torch.cat((kind.unit(merges), *far))
    h0[repeats:repeats + len(merges), 1] = merges
    lost, higher = merges.isinf().any(), []
    for value in found:
        bars = kind.unit(value)
        lost = lost | bars[:, 0].isinf().any() | (bars.isinf() & value.isfinite()).any()
        bars = bars[bars[:, 0] < bars[:, 1]]
        bars = bars[bars[:, 1].argsort(stable=True)]
        higher.append(bars[bars[:, 0].argsort(stable=True)])
    if lost:
        raise OverflowError("some values of the diagrams exceed float32")
    return [h0, *higher]
