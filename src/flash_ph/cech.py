"""Exact Čech persistent homology (H0 + H1) on CUDA.

The value of a simplex is the radius of its minimum enclosing ball. Edges with
a point inside their ball and obtuse triangles are removed by a discrete gradient
(Bjerkevik, Giunti, Schenfisch and Scolamiero 2026). A triangle is also dropped
if three triangles of smaller value through a fourth point have the same boundary.
This module applies these tests in the neighbour lists of a graph, and ``h1.py`` has
the rest, which it shares with Rips.

Internally all values are squared ball diameters in float64.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor

from flash_ph import edges
from flash_ph.edges import pair_squares
from flash_ph.graph import Graph
from flash_ph.h1 import Search, diagrams
from flash_ph.kernels import cech as kernels
from flash_ph.kernels import late as late_kernels
from flash_ph import late as shared
from flash_ph.late import MAX_AXES, Late, coordinate_error, emit
from flash_ph.rips import _as_points

# Relative margin of "clearly" inside or obtuse. A simplex within it is kept,
# which is always exact and only costs time.
_MARGIN = 1e-10
# Points tried as fourth points before each third point decides its own triangle. If they
# leave more than ``_MOST`` triangles on an edge, float64 decides.
_CENTRAL = 3
_MOST = 8
# Late pairs from which float64 first rules out most of them.
_MANY = 1 << 16
# Squares that differ by more than this factor need separate scales in float32.
_BAND = 2.0 ** -90
_FAR = 2.0 ** 60


def _ball_values(longest: Tensor, a: Tensor, b: Tensor) -> Tensor:
    """Squared ball diameters of non-obtuse triangles from squared sides.

    This form does not cancel for thin triangles. The clamp keeps every triangle
    at or above its longest edge, also for right angles and repeated points.
    """
    low, high = torch.minimum(a, b), torch.maximum(a, b)
    t = (high - longest) + low
    value = 2 * low * high * longest / (2 * low * high - t * t / 2)
    value = torch.where(t > 0, value, longest)
    return torch.maximum(longest, value.nan_to_num(0.0))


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
    lookup = graph.lookup()

    x, *_ = edges.screened(graph.points, longest)
    if d <= MAX_AXES and x.dtype == torch.float32:
        rows = graph.order.new_empty((count, 4))
        found = torch.zeros(1, dtype=torch.int64, device=device)
        kernels.nearby_witnesses[(graph.n,)](
            x, scaled, graph.near, graph.near_rank, *lookup, faces, rows, found, count,
            graph.n, d, begin, end, cut, coordinate_error(d), num_warps=1,
            LOOKUP=len(graph.table) > 0)
        rows = rows[:int(found)]
    else:
        rank = graph.order
        rows = graph.rows(((rank >= begin) & (rank < end)).nonzero()[:, 0])

    near_square, by_vertex = scaled[graph.near_rank], scaled[graph.rank]

    def triangles(rows, **options):
        launches = list(graph.by_width(rows))

        def launch(out, found, capacity):
            for order, width in launches:
                kernels.lens[(len(order),)](
                    order, rows, scaled, graph.near, graph.near_rank, near_square, by_vertex,
                    exact[1:], *lookup, faces, found, out, capacity, cut, CENTRAL=_CENTRAL,
                    MOST=_MOST, **options, **width)
        return emit(launch, 3, device, max(1 << 16, len(rows)))

    exact = torch.cat((squares.new_tensor([_MARGIN]), squares))
    out = triangles(rows, EXACT=False)
    unclear = faces[begin:end, 0] == -3
    if unclear.any():
        out = out[faces[out[:, 0].long(), 0] != -3]
        rows = graph.rows(graph.place[unclear.nonzero()[:, 0] + begin])
        out = torch.cat((out, triangles(rows, EXACT=True, enable_fp_fusion=False)))
    return out


class Cech:
    """Rules of a Čech filtration for ``h1.py``. Values are squared diameters."""

    lune, capped = False, True
    most, further, shortest = 1 / 3, 1.25, 0.75 - 1e-9

    @staticmethod
    def value(square: Tensor) -> Tensor:
        return square

    lengths = staticmethod(pair_squares)

    @staticmethod
    def square(value: float) -> float:
        return value

    @staticmethod
    def unit(value: Tensor) -> Tensor:
        """Radii."""
        return (value.sqrt() / 2).float()

    @staticmethod
    def is_witness(late: Late, i: Tensor, j: Tensor, m: Tensor) -> Tensor:
        """Whether m is clearly inside the ball of ij."""
        total = pair_squares(late.points, i, m) + pair_squares(late.points, j, m)
        return total < pair_squares(late.points, i, j) * (1 - _MARGIN)

    @staticmethod
    def search(graph: Graph, limit: float, rows: int) -> Search:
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
        return Search(faces, triangles[keep][order], ball)

    @staticmethod
    def settle(late: Late, pairs: Tensor) -> Tensor:
        """Pairs that a few points near their middle do not rule out as longest edges.

        This is the rule of ``kernels/late.py`` in float64, which also tells balls apart
        that are nearly equal, as for points on a circle.
        """
        if late.cutoff == math.inf or len(pairs) < _MANY:
            return pairs
        near = late.witnesses(pairs, stop=True)
        done, pairs, near = pairs[near < 0], pairs[near >= 0], near[near >= 0]
        for step in (0, 1, -1, 2, -2, 4, -4, 8, -8):
            p, q = pairs.T.contiguous()
            s = (near + step).clamp(0, late.n - 1)
            L, a, b = (pair_squares(late.points, *ends) for ends in ((p, q), (p, s), (q, s)))
            depth = (L - a - b) / (2 * L)
            off = (0.25 - depth - ((a - b) / L) ** 2 / 4).clamp_min(0)
            wide = (late.cutoff / L * (1 + 1e-12) - 1).clamp(0, 1 / 3)
            sure = depth - 1e-12
            left = (sure <= 0) | (sure * sure <= wide * (off + 1e-12))
            pairs, near = pairs[left], near[left]
        return torch.cat((done, pairs))

    @staticmethod
    def late_triangles(late: Late, pairs: Tensor) -> tuple[Tensor, Tensor]:
        """Needed triangles whose longest edge is one of some pairs.

        Returns their corners, with the ends of the pair first, and the values.
        """
        p, q = pairs.T.contiguous()
        cut = min(late.cutoff * late.scale ** 2 * (1 + late.margin), 1e18)
        options = dict(SIZE=shared._SIZE, num_warps=1)
        exact = late.points.T.contiguous(), p.new_tensor(
            [late.cutoff, 1 - _MARGIN], dtype=torch.float64)
        out = emit(lambda *out: len(p) and late_kernels.late_triangles[(len(p),)](
            late.x, exact[0], *late.blocks(), p, q, *out, *late.sizes(), cut, exact[1],
            late.error, late.margin, K=4, enable_fp_fusion=False, **options),
            2, p.device, most=shared.MOST_TRIANGLES)
        pair, r = out.T.contiguous()
        p, q = p[pair.long()], q[pair.long()]
        sides = [(p, q), (p, r), (q, r)]
        square = [pair_squares(late.points, *ends) for ends in sides]
        key = [late.keys(*ends) for ends in sides]
        ball = _ball_values(*square)
        keep = (ball < late.cutoff) & (square[1] + square[2] >= square[0] * (1 - _MARGIN))
        for side in (1, 2):
            # Keys break ties, so each triangle comes from exactly one longest edge.
            keep &= (square[side] < square[0]) | (
                (square[side] == square[0]) & (key[side] < key[0]))
        corners, ball = torch.stack((p, q, r), 1)[keep], ball[keep]
        if len(ball):
            p, q, r = corners.T.contiguous()
            covered = torch.empty_like(p)
            late_kernels.redundant[(len(p),)](
                late.x, *late.blocks(), p, q, r, covered, *late.sizes(), late.error,
                late.margin, **options)
            corners, ball = corners[covered == 0], ball[covered == 0]
        return corners, ball


@torch.no_grad()
def cech_persistence(
    points, max_radius: float = float("inf"), max_dim: int = 1,
) -> list[Tensor]:
    """Exact Čech persistent homology (H0 + H1) over Z/2 on CUDA.

    A simplex enters at the radius of its minimum enclosing ball. This is the
    filtration of the union of balls of that radius around the points.
    Values are radii, so an edge enters at half its length. ``rips_persistence``
    uses the full edge length instead.

    Parameters
    ----------
    points : (n, d) array-like
        Point cloud coordinates. NumPy arrays are moved to CUDA.
    max_radius : float
        Maximum radius (strict < inequality). Default: no limit.
    max_dim : int
        0 (H0 only) or 1 (H0 + H1). Default 1.

    Returns
    -------
    list[Tensor]
        One diagram per dimension, each (K, 2) float32, sorted by (birth, death).
        Classes alive at ``max_radius`` have death ``inf``. H1 bars whose
        endpoints agree in float32 are omitted.

    Notes
    -----
    The search uses neighbour lists of a graph, which take about 140 bytes per edge.
    Without a radius, or with a large one, the shortest pairs usually suffice.

    Squared lengths are float64 sums. Simplices whose exact values differ by less
    than their rounding error count as tied, also at the cutoff.
    """
    if not max_radius >= 0:
        raise ValueError(f"max_radius must be non-negative, got {max_radius}")
    if max_dim not in (0, 1):
        raise ValueError(f"max_dim must be 0 or 1, got {max_dim}")
    points = _as_points(points)
    if not points.is_cuda:
        raise RuntimeError("cech_persistence requires CUDA")
    # Repeated points meet at radius 0, also if this square underflows.
    radius = float(max_radius)
    cutoff = max(4 * radius * radius, 5e-324) if radius else 0.0
    with torch.cuda.device(points.device):
        return diagrams(Cech, points, cutoff, max_dim)
