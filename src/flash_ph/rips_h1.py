"""H0 and H1 of a Rips filtration on CUDA, from its critical triangles only.

The link of edge ab holds the common neighbours of a and b by earlier edges,
joined by the earlier edges among them.

1. An edge with an empty link joins two components or starts an H1 class.
2. Any other edge ab is paired with a first triangle abx at the same value, for
   any vertex x of its link. In later boundaries, ax and xb can replace ab.
3. If the link is connected, every other triangle at ab has a boundary that is
   a sum of earlier ones, and ends nothing. In general one critical triangle
   per further component is enough (Koyama, Mémoli, Robins and Turner,
   arXiv:2307.16333, Theorem 4.1).

Repeating step 2 turns the boundary of a critical triangle into a sum of
births. This is the gradient flow of a discrete Morse function, as in the
distilled filtration of Koyama, Robins and Turner (arXiv:2412.07805). Only the
small matrix of births and critical triangles is reduced, on the CPU.
"""
from __future__ import annotations

import math

import torch
import triton
from torch import Tensor

from flash_ph._h1_pairs import LOW, cancel_pairs, killing_triangles
from flash_ph.boruvka import spanning_forest
from flash_ph.kernels import critical as kernels
from flash_ph.rips_graph import Graph
from flash_ph.rips_prefix import find_prefixes, first_limit, next_limit

# Largest share of the links that a search from coordinates may leave open.
_LEFT = 1 / 2
# Lanes of the link search. An edge needs one per earlier neighbour of an end.
_WIDTHS = (32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384)
# Dense graphs: points, first edge per point, fewest edges, growth between the
# graphs whose bits are compared, and how many graphs or bytes are held at once.
_BIT_POINTS = 32_768
_BIT_FIRST = 16
_BIT_EDGES = 4096
_BIT_RATIO = 1.04
_BIT_GRAPHS = 128
_BIT_BYTES = 1 << 30
# Critical triangles expected at least.
_CAPACITY = 1 << 16
# Points in the sample that predicts when long classes die.
_SAMPLE = 512
# Critical triangles in all, which the reduction numbers with int32.
_MAX_TRIANGLES = (1 << 31) - 1
# Boundary entries held at once.
_MAX_ENTRIES = 1 << 27


def _add_bits(bits: Tensor, graph: Tensor, i: Tensor, j: Tensor) -> None:
    """Set entries (i, j) and (j, i) of the bit matrix of each edge's graph."""
    _, n, words = bits.shape
    for part in torch.arange(len(i), device=i.device).split(1 << 24):
        g, u, v = graph[part], i[part], j[part]
        for row, column in ((u, v), (v, u)):
            bit = (torch.ones_like(column) << (column & 31)).int()
            bits.view(-1).index_add_(0, (g * n + row) * words + (column >> 5), bit)


def _settle_connected(graph: Graph, faces: Tensor, begin: int, end: int) -> bool:
    """Fill ``faces`` for wide links that are provably connected.

    Links of dense graphs have many vertices, but almost all are connected.
    Bit operations on whole adjacency rows of two graphs, one with a little
    fewer and one with a little more edges, prove this for most edges. A second
    pass repeats it for the others with exact rows, which are longer to read.
    Edges from ``begin`` to ``end`` that need a search get -2. Returns whether
    there are others.
    """
    n, device = graph.n, faces.device
    words = (n + 31) // 32
    faces[begin:end] = -2
    first = max(begin, _BIT_FIRST * n)
    if n > _BIT_POINTS or end - first < _BIT_EDGES:
        return False
    graphs = math.ceil(math.log(end / first) / math.log(_BIT_RATIO))
    # Compare all bit matrices with all neighbour lists.
    if graphs * n * words > 2 * end * end / n:
        return False
    cached = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    if 8 * n * n + 2 * _BIT_BYTES > torch.cuda.mem_get_info(device)[0] + cached:
        return False

    ratio = (end / first) ** (1 / graphs)
    bounds = [round(first * ratio ** g) for g in range(graphs)] + [end]
    ends = graph.ends(slice(end))
    i, j = ends.long().T
    ranks = torch.full((n * n,), torch.iinfo(torch.int32).max,
                       dtype=torch.int32, device=device)
    rank = torch.arange(end, dtype=torch.int32, device=device)
    ranks[i * n + j] = rank
    ranks[j * n + i] = rank
    base = torch.zeros((1, n, words), dtype=torch.int32, device=device)
    _add_bits(base, torch.zeros_like(i[:first]), i[:first], j[:first])
    held = min(_BIT_GRAPHS, max(1, _BIT_BYTES // (4 * n * words)))
    lanes = max(32, triton.next_power_of_2(words))
    for g in range(0, graphs, held):
        limits = bounds[g:g + held + 1]
        part = slice(limits[0], limits[-1])
        # Graph k has all edges below limits[k].
        index = torch.searchsorted(
            torch.tensor(limits, dtype=torch.int32, device=device), rank[part], right=True)
        bits = torch.zeros((len(limits), n, words), dtype=torch.int32, device=device)
        bits[0] = base[0]
        _add_bits(bits, index, i[part], j[part])
        torch.cumsum(bits, 0, dtype=torch.int32, out=bits)
        kernels.connected_links[(part.stop - part.start,)](
            rank[part], ends, (index - 1).int(), bits, ranks, faces,
            n, words, max(1, round(math.log(3) / math.log(ratio))),
            WORDS=lanes, TRIES=40, EXACT=False, num_warps=max(1, lanes // 256),
        )
        base = bits[-1:].clone()
        del bits
    left = _unsettled(faces, first, end)
    if len(left):
        kernels.connected_links[(len(left),)](
            left, ends, torch.zeros_like(left), base, ranks, faces,
            n, words, 0, WORDS=lanes, TRIES=200, EXACT=True,
            num_warps=min(8, max(1, lanes // 32)),
        )
    return True


def _unsettled(faces: Tensor, begin: int, end: int) -> Tensor:
    return (faces[begin:end, 0] == -2).nonzero()[:, 0].int() + begin


def _settle_central(graph: Graph, faces: Tensor, begin: int, end: int) -> Tensor | None:
    """Fill ``faces`` for links with a vertex that provably sees all others.

    Returns rows of the edges that are left, or None if a search in the lists is
    faster for all.
    """
    axes = graph.axes(begin, end)
    if axes is None:
        return None
    x, margin, short = axes
    d, n = x.shape
    left = graph.order.new_empty((int((end - begin) * _LEFT), 4))
    count = torch.zeros(1, dtype=torch.int64, device=x.device)
    kernels.central_links[(n,)](
        x, graph.near, graph.near_rank, *graph.lookup(), faces, left, count, len(left),
        n, d, begin, end, margin, short, BY_RANK=2 * (end - begin) < len(graph.order),
        LOOKUP=len(graph.table) > 0, num_warps=1)
    found = int(count)
    return left[:found] if found <= len(left) else None


def _critical_triangles(graph: Graph, faces: Tensor, begin: int, end: int) -> Tensor | None:
    """Search the links of edges ``begin`` to ``end``.

    Fills their rows of ``faces`` with the other two edges of their first
    triangle, or -1. Returns critical triangles as sorted rows of edges, last
    edge first, or None if a link is too wide or they are too many.
    """
    device = faces.device
    dense = _settle_connected(graph, faces, begin, end)
    rows = None if dense else _settle_central(graph, faces, begin, end)
    if rows is None:
        # In tile order, programs that run together read the same neighbour lists.
        rank = graph.order
        if dense:
            todo = (faces[rank.clamp_max(end - 1), 0] == -2) & (rank >= begin) & (rank < end)
            at = todo.nonzero()[:, 0]
        elif end - begin < len(rank):
            at = ((rank >= begin) & (rank < end)).nonzero()[:, 0]
        else:
            at = torch.arange(len(rank), device=device)
        rows = graph.rows(at)
    widths = torch.tensor(_WIDTHS, dtype=torch.int32, device=device)
    kind = torch.searchsorted(widths, rows[:, 3].contiguous()).to(torch.uint8)
    kind, order = kind.sort(stable=True)
    kinds = torch.arange(len(_WIDTHS), dtype=torch.uint8, device=device)
    stops = torch.searchsorted(kind, kinds, right=True).tolist()
    if stops[-1] < len(rows):
        return None
    capacity = max(_CAPACITY, len(rows) // 4)
    while True:
        count = torch.zeros(1, dtype=torch.int64, device=device)
        out = torch.empty((capacity, 3), dtype=torch.int32, device=device)
        for width, start, stop in zip(_WIDTHS, [0] + stops, stops):
            if start < stop:
                kernels.link_components[(stop - start,)](
                    order[start:stop], rows, graph.near, graph.near_rank,
                    *graph.lookup(), faces, count, out, capacity,
                    WIDTH=width, LOOKUP=len(graph.table) > 0,
                    num_warps=min(32, max(1, width // 64)),
                )
        found = int(count)
        if found <= capacity:
            break
        if found > _MAX_TRIANGLES:
            return None
        capacity = found
    out = out[:found]
    return out[(out[:, 0].long() << 32 | out[:, 1]).argsort()]


def _flow(faces: Tensor, triangles: Tensor, row: int) -> Tensor | None:
    """Births in the boundaries of triangles, as keys ``row << 32 | birth``.

    Returns None if several triangles need too many entries at once.
    """
    row = torch.arange(row, row + len(triangles), device=faces.device)
    edge = torch.cat((faces[triangles[:, 0].long()], triangles[:, 1:]), dim=1)
    most = _MAX_ENTRIES // 8 if len(triangles) > 1 else math.inf
    return _substitute(faces, (row[:, None] << 32 | edge).flatten(), most)


def _substitute(faces: Tensor, key: Tensor, most: float) -> Tensor | None:
    """Replace the edges in keys ``row << 32 | edge`` until only births are left."""
    nothing = len(faces) - 1
    key = cancel_pairs(key)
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


def _boundaries(faces: Tensor, triangles: Tensor, row: int) -> list[Tensor]:
    todo, done = [(0, len(triangles))], []
    while todo:
        begin, end = todo.pop()
        key = _flow(faces, triangles[begin:end], row + begin)
        if key is None:
            middle = (begin + end) // 2
            todo += [(begin, middle), (middle, end)]
        else:
            done.append(key)
    return done


def _last_death(points: Tensor, cutoff: float) -> float:
    """All H1 classes that a sample of the points shows are dead below this length.

    A cycle through points of the sample that bounds there also bounds in the
    whole cloud. So this is a bound for its class, and a good guess for others.
    It is infinite if a class of the sample does not die, or without a sample.
    """
    if len(points) < 4 * _SAMPLE:
        return math.inf
    generator = torch.Generator(points.device).manual_seed(0)
    some = torch.randperm(len(points), device=points.device, generator=generator)
    found = rips_h0_h1(points[some[:_SAMPLE]], cutoff)
    if not found or not len(found[1]):
        return math.inf
    last = found[1][:, 1].max()
    return float(torch.nextafter(last, last.new_tensor(math.inf)))


@torch.no_grad()
def rips_h0_h1(points: Tensor, cutoff: float) -> tuple[Tensor, Tensor] | None:
    """Lengths at which components merge, ascending, and the unsorted H1 diagram.

    Returns None if some edge has more than 16,384 earlier neighbours at both
    ends and bit rows do not settle its link, or for 2**31 critical triangles.
    """
    n, device = points.shape[0], points.device
    source = find_prefixes(points, cutoff)
    if source is None:
        return points.new_empty(0), points.new_empty((0, 2))
    limit, late, late_length = first_limit(source, n)
    late, late_length = late.to(device), late_length.to(points)
    faces = late.new_empty((0, 2))
    open_ = torch.empty(0, dtype=torch.long, device=device)
    begin = count = 0
    values, boundary = [], []
    while True:
        graph, end = source.below(limit)
        # Births stand for themselves, and the last row for a sum without terms.
        nothing = len(graph.length)
        if len(faces) != nothing + 1:
            known, faces = faces, late.new_empty((nothing + 1, 2))
            faces[:begin] = known[:begin]
        found = _critical_triangles(graph, faces, begin, end)
        if found is None or count + len(found) > _MAX_TRIANGLES:
            return None
        open_ = torch.cat((open_, (faces[begin:end, 0] < 0).nonzero()[:, 0] + begin))
        keep = late_length >= limit
        late, late_length = late[keep], late_length[keep]
        length = torch.cat((graph.length[open_], late_length))
        ends = torch.cat((graph.ends(open_), late))
        joins = spanning_forest(*ends.T.contiguous(), n)
        starts = torch.ones_like(length, dtype=torch.bool)
        starts[joins] = False
        births = open_[starts[:len(open_)]]
        later = late_length[starts[len(open_):]]

        faces[nothing] = nothing
        faces[open_] = nothing
        faces[births, 0] = births.int()
        boundary += _boundaries(faces, found, count)
        values.append(graph.length[found[:, 0]])
        count += len(found)
        killer = killing_triangles(births, torch.cat(boundary), nothing + 1, count)
        dies = killer >= 0
        birth = graph.length[births]
        left = birth[~dies]
        if limit == math.inf or not (len(left) or len(later)):
            break
        # Classes that started long ago may live long. Others die soon.
        long = len(left) and float(left.max()) < limit / 2
        begin = end
        limit = next_limit(source, limit, float(later[-1]) if len(later) else None,
                           _last_death(points, cutoff) if long else 0.0)
    death = torch.full_like(birth, torch.inf)
    death[dies] = torch.cat(values)[killer[dies]]
    return length[joins], torch.stack((birth, death), dim=1)[birth < death]
