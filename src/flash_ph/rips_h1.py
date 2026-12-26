"""H0 and H1 of a Rips filtration on CUDA, from its critical triangles only.

The link of edge ab holds the common neighbours of a and b by earlier edges,
joined by the earlier edges among them.

1. An edge with an empty link joins two components or starts an H1 class.
2. Any other edge ab is paired with a first triangle abx at the same value. In
   later boundaries, the earlier edges ax and xb can replace ab.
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
from typing import NamedTuple

import torch
import triton
from torch import Tensor

from flash_ph._h1_pairs import cancel_pairs, killing_triangles
from flash_ph.boruvka import spanning_forest
from flash_ph.kernels import critical as kernels
from flash_ph.rips import RipsFiltration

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
# Edges worth a trial with a shorter filtration.
_STAGE = 2_000_000
# Boundary entries held at once.
_MAX_ENTRIES = 1 << 27


class _Near(NamedTuple):
    """Neighbour lists in filtration order.

    Edge e joins ``a[e]`` and ``b[e]``, where a has at most as many earlier
    neighbours as b. They are the ``size[e]`` entries from ``start[e]`` of
    ``vertex``, and ``rank`` holds the edges to them.
    """
    a: Tensor
    b: Tensor
    start: Tensor
    size: Tensor
    vertex: Tensor
    rank: Tensor


def _near_lists(filt: RipsFiltration) -> _Near:
    ends = torch.stack((filt.edge_i, filt.edge_j), dim=1)
    # Entries 2e and 2e + 1 are the two directions of edge e.
    order = ends.flatten().argsort(stable=True)
    place = torch.empty_like(order)
    place[order] = torch.arange(len(order), device=order.device)
    earlier = place.view(-1, 2) - filt.vert_adj_ptr[ends.long()]
    swap = earlier[:, 1] < earlier[:, 0]
    a = torch.where(swap, ends[:, 1], ends[:, 0])
    return _Near(
        a, torch.where(swap, ends[:, 0], ends[:, 1]),
        filt.vert_adj_ptr[a.long()], earlier.amin(1).int(),
        ends.flip(1).flatten()[order], (order >> 1).int(),
    )


def _search_steps(filt: RipsFiltration) -> int:
    return int(filt.vert_adj_ptr.diff().max()).bit_length()


def _last_open_edge(filt: RipsFiltration, near: _Near) -> int:
    """Last edge with an empty link. No component or class starts later."""
    end, size, block = filt.edge_i.numel(), 4096, 64
    steps = _search_steps(filt)
    while end:
        begin = max(0, end - size)
        closes = torch.empty(end - begin, dtype=torch.int8, device=near.a.device)
        kernels.closes_triangle[(triton.cdiv(end - begin, block),)](
            near.a, near.b, near.start, near.size, near.vertex,
            filt.vert_adj_ptr, filt.vert_adj_idx, filt.vert_adj_rank,
            closes, begin, end, steps, BLOCK=block, num_warps=2,
        )
        open_ = (closes == 0).nonzero()
        if len(open_):
            return begin + int(open_[-1])
        end, size = begin, 16 * size
    return -1


def _stages(filt: RipsFiltration, near: _Near):
    """Ends of prefixes to try before the whole filtration.

    After the last open edge, H1 classes only die. Once a longer prefix has none
    left, later edges cannot matter.
    """
    E = filt.edge_i.numel()
    if E > _STAGE:
        end = 2 * (_last_open_edge(filt, near) + 1)
        while E - end > _STAGE:
            yield end
            end = max(8 * end, end + _STAGE)
    yield E


def _add_bits(bits: Tensor, graph: Tensor, i: Tensor, j: Tensor) -> None:
    """Set entries (i, j) and (j, i) of the bit matrix of each edge's graph."""
    _, n, words = bits.shape
    for part in torch.arange(len(i), device=i.device).split(1 << 24):
        g, u, v = graph[part], i[part], j[part]
        for row, column in ((u, v), (v, u)):
            bit = (torch.ones_like(column) << (column & 31)).int()
            bits.view(-1).index_add_(0, (g * n + row) * words + (column >> 5), bit)


def _settle_connected(filt, near, faces, begin, end) -> Tensor:
    """Fill ``faces`` for wide links that are provably connected.

    Links of dense graphs have many vertices, but almost all are connected.
    Bit operations on whole adjacency rows of two graphs, one with a little
    fewer and one with a little more edges, prove this for most edges. A second
    pass repeats it for the others with exact rows, which are longer to read.
    Returns the edges from ``begin`` to ``end`` that need a search.
    """
    n, device = filt.n, faces.device
    words = (n + 31) // 32
    edges = torch.arange(begin, end, dtype=torch.int32, device=device)
    first = max(begin, _BIT_FIRST * n)
    if n > _BIT_POINTS or end - first < _BIT_EDGES:
        return edges
    graphs = math.ceil(math.log(end / first) / math.log(_BIT_RATIO))
    # Compare all bit matrices with all neighbour lists.
    if graphs * n * words > 2 * end * end / n:
        return edges
    cached = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    if 8 * n * n + 2 * _BIT_BYTES > torch.cuda.mem_get_info(device)[0] + cached:
        return edges

    ratio = (end / first) ** (1 / graphs)
    bounds = [round(first * ratio ** g) for g in range(graphs)] + [end]
    i, j = filt.edge_i[:end].long(), filt.edge_j[:end].long()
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
        graph = torch.searchsorted(
            torch.tensor(limits, dtype=torch.int32, device=device), rank[part], right=True)
        bits = torch.zeros((len(limits), n, words), dtype=torch.int32, device=device)
        bits[0] = base[0]
        _add_bits(bits, graph, i[part], j[part])
        torch.cumsum(bits, 0, dtype=torch.int32, out=bits)
        kernels.connected_links[(part.stop - part.start,)](
            rank[part], near.a, near.b, (graph - 1).int(), bits, ranks, faces,
            n, words, max(1, round(math.log(3) / math.log(ratio))),
            WORDS=lanes, TRIES=40, EXACT=False, num_warps=max(1, lanes // 256),
        )
        base = bits[-1:].clone()
    left = _unsettled(faces, first, end)
    if len(left):
        kernels.connected_links[(len(left),)](
            left, near.a, near.b, torch.zeros_like(left), base, ranks, faces,
            n, words, 0, WORDS=lanes, TRIES=200, EXACT=True,
            num_warps=min(8, max(1, lanes // 32)),
        )
    return torch.cat((edges[:first - begin], _unsettled(faces, first, end)))


def _unsettled(faces: Tensor, begin: int, end: int) -> Tensor:
    return (faces[begin:end, 0] == -2).nonzero()[:, 0].int() + begin


def _critical_triangles(filt, near, faces, begin, end) -> Tensor | None:
    """Search the links of edges ``begin`` to ``end``.

    Fills their rows of ``faces`` with the other two edges of their first
    triangle, or -1. Returns critical triangles as sorted rows of edges, last
    edge first, or None if a link is too wide.
    """
    edges = _settle_connected(filt, near, faces, begin, end)
    size, order = near.size[edges].sort()
    edges = edges[order]
    widths = torch.tensor(_WIDTHS, dtype=torch.int32, device=edges.device)
    stops = torch.searchsorted(size, widths, right=True).tolist()
    if stops[-1] < len(edges):
        return None
    steps = _search_steps(filt)
    capacity = max(_CAPACITY, len(edges) // 4)
    while True:
        count = torch.zeros(1, dtype=torch.int32, device=edges.device)
        out = torch.empty((capacity, 3), dtype=torch.int32, device=edges.device)
        for width, start, stop in zip(_WIDTHS, [0] + stops, stops):
            if start < stop:
                kernels.link_components[(stop - start,)](
                    edges[start:stop], near.a, near.b, near.start, near.size,
                    near.vertex, near.rank, filt.vert_adj_ptr, filt.vert_adj_idx,
                    filt.vert_adj_rank, faces, count, out, capacity, steps,
                    WIDTH=width, num_warps=min(32, max(1, width // 64)),
                )
        found = int(count)
        if found <= capacity:
            break
        capacity = found
    out = out[:found]
    return out[(out[:, 0].long() << 32 | out[:, 1]).argsort()]


def _flow(faces: Tensor, triangles: Tensor, row: int) -> Tensor | None:
    """Births in the boundaries of triangles, as keys ``row * len(faces) + birth``.

    Returns None if several triangles need too many entries at once.
    """
    Q, nothing = len(faces), len(faces) - 1
    row = torch.arange(row, row + len(triangles), device=faces.device)
    edge = torch.cat((faces[triangles[:, 0].long()], triangles[:, 1:]), dim=1)
    key = cancel_pairs((row[:, None] * Q + edge).flatten())
    while len(key):
        edge = key % Q
        if (faces[edge, 0] == edge).all():
            break
        if len(key) > _MAX_ENTRIES // 8 and len(triangles) > 1:
            return None
        after = edge
        for _ in range(3):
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


@torch.no_grad()
def rips_h0_h1(filt: RipsFiltration) -> tuple[Tensor, Tensor] | None:
    """Edges of the minimum spanning forest and the unsorted H1 diagram.

    Returns None if some edge has more than 16,384 earlier neighbours at both
    ends and bit rows do not settle its link.
    """
    E, device = filt.edge_i.numel(), filt.edge_i.device
    if not E:
        return torch.empty(0, dtype=torch.long, device=device), filt.edge_dist.new_empty((0, 2))
    near = _near_lists(filt)
    # Births stand for themselves, and row E for a sum without terms.
    faces = torch.empty((E + 1, 2), dtype=torch.int32, device=device)
    triangles, boundary = [], []
    begin = count = 0
    for end in _stages(filt, near):
        found = _critical_triangles(filt, near, faces, begin, end)
        if found is None:
            return None
        if not begin:
            open_ = (faces[:end, 0] < 0).nonzero()[:, 0]
            joins = spanning_forest(filt.edge_i[open_], filt.edge_j[open_], filt.n)
            forest = open_[joins]
            starts = torch.ones_like(open_, dtype=torch.bool)
            starts[joins] = False
            births = open_[starts]
            faces[E] = E
            faces[open_] = E
            faces[births, 0] = births.int()
        boundary += _boundaries(faces, found, count)
        triangles.append(found[:, 0])
        count += len(found)
        killer = killing_triangles(births, torch.cat(boundary), E + 1, count)
        dies = killer >= 0
        if dies.all():
            break
        begin = end
    birth = filt.edge_dist[births]
    death = torch.full_like(birth, torch.inf)
    death[dies] = filt.edge_dist[torch.cat(triangles)[killer[dies]].long()]
    return forest, torch.stack((birth, death), dim=1)[birth < death]
