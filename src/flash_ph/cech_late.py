"""Čech pairs and triangles beyond the limit of a graph, without lists of all pairs.

``cech_graph.py`` has a graph with all pairs below a limit. Of the pairs from there on,
near neighbours in the graph settle nearly all. For each other one, a program scans the
points near it. Blocks of points are skipped if the balls around them are too far away.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor
import triton
import triton.language as tl

from flash_ph import edges
from flash_ph.cech import _MARGIN, _ball_values
from flash_ph.edges import pair_squares
from flash_ph.kernels import cech_late as kernels

# Coordinates are used up to this dimension.
MAX_AXES = 64
# Limits for one search: points times blocks that near neighbours leave open, and pairs
# that they leave open.
_OPEN_BLOCKS = 1 << 25
_DOUBTFUL = 1 << 24
# Points per block in the scans.
_SIZE = 128
# Squares scaled to at most 1 lose digits below this. Those of coordinates above the
# second number could overflow.
_FLOOR = 2.0 ** -80
_LARGEST = 2.0 ** 55


def coordinate_error(d: int) -> float:
    """Bound for the error of a depth from float32 coordinates, see ALGORITHM.md."""
    return (8 * d + 32) * 2.0 ** -24


def _listed(launch, most: int, device) -> Tensor | None:
    """Rows of two numbers that a kernel appends, or None if there are too many."""
    out = torch.empty((most, 2), dtype=torch.int32, device=device)
    count = torch.zeros(1, dtype=torch.int64, device=device)
    launch(out, count, most)
    return out[:int(count)] if int(count) <= most else None


class Late:
    """Distinct points in spatial order, for pairs with squares below ``cutoff``."""

    def __init__(self, points: Tensor, cutoff: float):
        self.points, self.cutoff = points, cutoff
        self.n, self.d = points.shape
        reach = max(math.sqrt(cutoff), 2.0 ** -149)
        self.x, *_ = edges.screened(points, reach)
        largest = float(points.abs().max())
        self.scale = 2.0 ** -math.frexp(reach if cutoff < math.inf else largest)[1]
        self.error = coordinate_error(self.d)
        # Relative margin of sums of squares and balls.
        self.margin = max(1e-5, 8 * (self.d + 4) * 2.0 ** -24)
        self.end = min(cutoff * self.scale ** 2, 1e18)
        self.usable = (self.x.dtype == torch.float32 and self.d <= MAX_AXES
                       and float(self.x.abs().max()) <= _LARGEST)
        self._scan = None

    def _balls(self, size: int) -> tuple[Tensor, Tensor]:
        """Centres and radii of balls around blocks of consecutive points."""
        blocks = triton.cdiv(self.n, size)
        fill = self.x[:, -1:].expand(-1, size * blocks - self.n)
        members = torch.cat((self.x, fill), 1).double().view(self.d, blocks, size)
        centre = members.mean(2)
        radius = (members - centre[:, :, None]).square().sum(0).amax(1).sqrt()
        # Room for rounding, also of the middle of a pair.
        radius = radius * (1 + self.error) + self.error * self.d * centre.abs().amax(0)
        return centre.float(), radius.float()

    def _blocks(self) -> tuple[Tensor, Tensor]:
        if self._scan is None:
            self._scan = self._balls(_SIZE)
        return self._scan

    def open_pairs(self, graph, limit: float, owner: bool = False):
        """Pairs from ``limit`` on that near neighbours do not settle, with squares.

        They may be critical, or with ``owner`` the longest edge of a needed triangle.
        Shorter pairs come first. None if there are very many or float32 is too coarse.
        ``graph`` has lists with the nearest neighbours of all points.
        """
        if not self.usable or limit * self.scale ** 2 < _FLOOR:
            return None
        n, d, x, device = self.n, self.d, self.x, self.x.device
        blocks = triton.cdiv(n, 32)
        reach = math.sqrt(self.end)
        low = math.sqrt(limit) * self.scale * (1 - self.error)
        found = _listed(lambda *out: kernels.open_blocks[(n,)](
            x, *self._balls(32), graph.near, graph.ptr, *out, n, d, blocks, low,
            reach * (1 + self.error), self.error, OWNER=owner, num_warps=1),
            min(n * blocks, _OPEN_BLOCKS), device)
        if found is None:
            return None
        pairs = found
        if len(found):
            generator = torch.Generator(device).manual_seed(0)
            sample = torch.randint(n, (32,), dtype=torch.int32, device=device,
                                   generator=generator)
            pairs = _listed(lambda *out: kernels.later_pairs[(len(found),)](
                x, graph.near, graph.ptr, sample, found, *out, n, d,
                limit * self.scale ** 2, self.end, self.error, OWNER=owner, num_warps=1),
                min(n * (n - 1) // 2, _DOUBTFUL), device)
            if pairs is None:
                return None
        if len(pairs):
            keep = pairs.new_empty(len(pairs))
            kernels.other_end[(triton.cdiv(len(pairs), 32),)](
                x, graph.near, graph.ptr, pairs, keep, len(pairs), n, d, self.end,
                self.error, OWNER=owner, num_warps=1)
            pairs = pairs[keep != 0]
        square = pair_squares(self.points, *pairs.T, self.cutoff)
        keep = (square >= limit) & (square < math.inf)
        square, order = square[keep].sort(stable=True)
        return pairs[keep][order], square

    def inner_points(self, pairs: Tensor, stop: bool = False) -> Tensor:
        """A point clearly inside the ball of each pair, or -1 if there is none.

        It is the one closest to the middle, or with ``stop`` any of them.
        """
        points = self.points
        i, j = pairs.T.contiguous()
        square = pair_squares(points, i, j)
        out = torch.empty_like(i)
        some = torch.arange(len(i), device=i.device)
        for kind in (tl.float32, tl.float64):
            if not len(some):
                break
            m = torch.empty_like(i[some])
            # In float64 these are the sums that decide below. Scaled coordinates could
            # be rounded.
            y = self.x if kind == tl.float32 else points.T.contiguous()
            kernels.deepest_points[(len(some),)](
                self.x, y, *self._blocks(), i[some], j[some], m, self.n, self.d,
                len(self._blocks()[1]), self.error, self.margin, DT=kind, STOP=stop,
                SIZE=_SIZE, num_warps=4, enable_fp_fusion=False)
            near = m.clamp_min(0)
            total = pair_squares(points, i[some], near) + pair_squares(points, j[some], near)
            total[m < 0] = math.inf
            inside = total < square[some] * (1 - _MARGIN)
            out[some] = torch.where(inside, m, -1)
            # If float32 cannot tell, float64 repeats the search.
            some = some[~inside & (total < square[some] * (1 + self.margin))]
        return out

    def triangles(self, pairs: Tensor) -> tuple[Tensor, Tensor]:
        """Needed triangles whose longest edge is one of ``pairs``, by value.

        Returns rows of corners, the longest edge first, and the values.
        """
        points, capacity = self.points, 1 << 20
        p, q = pairs.T.contiguous()
        cut = min(self.cutoff * self.scale ** 2 * (1 + self.margin), 1e18)
        sizes = self.n, self.d, len(self._blocks()[1])
        while True:
            out = torch.empty((capacity, 2), dtype=torch.int32, device=p.device)
            count = torch.zeros(1, dtype=torch.int64, device=p.device)
            if len(p):
                kernels.late_triangles[(len(p),)](
                    self.x, *self._blocks(), p, q, out, count, capacity, *sizes, cut,
                    self.error, self.margin, SIZE=_SIZE, K=4, num_warps=4)
            if int(count) <= capacity:
                break
            capacity = int(count)
        pair, r = out[:int(count)].T.contiguous()
        p, q = p[pair.long()], q[pair.long()]
        square = [pair_squares(points, *ends) for ends in ((p, q), (p, r), (q, r))]
        key = [self.keys(*ends) for ends in ((p, q), (p, r), (q, r))]
        ball = _ball_values(*square)
        keep = (ball < self.cutoff) & (square[1] + square[2] >= square[0] * (1 - _MARGIN))
        for side in (1, 2):
            # Keys break ties, so each triangle comes from exactly one longest edge.
            keep &= (square[side] < square[0]) | (
                (square[side] == square[0]) & (key[side] < key[0]))
        corners, ball = torch.stack((p, q, r), 1)[keep], ball[keep]
        if len(ball):
            p, q, r = corners.T.contiguous()
            covered = torch.empty_like(p)
            kernels.redundant[(len(p),)](
                self.x, *self._blocks(), p, q, r, covered, *sizes, self.error,
                self.margin, SIZE=_SIZE, num_warps=4)
            corners, ball = corners[covered == 0], ball[covered == 0]
        ball, order = ball.sort(stable=True)
        return corners[order], ball

    def keys(self, i: Tensor, j: Tensor) -> Tensor:
        """A number for each pair, whatever the order of its ends."""
        return torch.minimum(i, j).long() * self.n + torch.maximum(i, j)
