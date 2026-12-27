"""Prefixes of a Rips filtration that are enough for its H0 and H1 diagrams.

An edge is open if its link is empty, so that no earlier edges join its ends to a
common neighbour. Other edges join no components and start no H1 class, and all
classes that exist after them come from before. Suppose that a prefix of the
filtration has no H1 class left. If every later open edge joins two components,
no class ever starts again, and only these edges still matter, for H0.

Without a cutoff, a short prefix usually has this property. Both classes below
offer prefixes and find the open edges after them.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor
import triton

from flash_ph import edges
from flash_ph.kernels import critical as kernels
from flash_ph.rips_graph import Graph, build

# A matrix of all lengths is used for graphs with at least so many edges and such
# a share of the n^2 entries.
_MATRIX_EDGES = 1_500_000
_MATRIX_SHARE = 1 / 32
# Fewest edges, in all and per point, worth a trial with a part of complete lists.
_LIST_EDGES = (2_000_000, 128)
# Edges per point in the first prefix.
_FIRST = 24
# Later open edges per point that may be left out of it if that saves most edges.
# They often join outliers or distant clusters.
_LATE = 1 / 64


class ListPrefixes:
    """Prefixes of a graph with lists for all edges."""

    # A longer prefix only costs the search of its additional edges.
    incremental = True

    def __init__(self, points: Tensor, cutoff: float, tiles: edges.Tiles):
        def lengths(i, j):
            value = edges.pair_lengths(points, i, j, cutoff)
            edges.check_finite(value, cutoff)
            return value.masked_fill_(value < 0, math.inf)

        self.graph = build(tiles, points, lengths)
        self.edges = len(self.graph.length)
        self.worth_a_trial = self.edges > max(
            _LIST_EDGES[0], _LIST_EDGES[1] * len(points))

    def count(self, length: float) -> int:
        """Number of edges of at most this length."""
        return int(torch.searchsorted(self.graph.length, length, right=True))

    def quantile(self, count: int) -> float:
        """The first length after that of edge ``count``."""
        return _next_value(self.graph.length, count)

    def below(self, limit: float) -> tuple[Graph, int]:
        """A graph and how many of its edges are shorter than ``limit``."""
        return self.graph, int(torch.searchsorted(self.graph.length, limit))

    def open_from(self, limit: float) -> tuple[Tensor, Tensor] | None:
        """Open edges from this length on, as pairs and lengths. None if many."""
        begin = self.below(limit)[1]
        rank = torch.arange(begin, self.edges, dtype=torch.int32, device=self.graph.ptr.device)
        if len(rank):
            generator = torch.Generator(rank.device).manual_seed(0)
            some = torch.randint(len(rank), (1 << 16,), device=rank.device, generator=generator)
            share = float((self._links(rank[some]) == 0).float().mean())
            if share * len(rank) > 2 * _LATE * self.graph.n:
                return None
            rank = self._unsure(rank)
            rank = rank[self._links(rank) == 0]
        rank = rank.long()
        return self.graph.ends(rank), self.graph.length[rank]

    def _unsure(self, rank: Tensor) -> Tensor:
        """Those of consecutive edges for which no nearby point settles that they are not open."""
        graph = self.graph
        begin = self.edges - len(rank)
        axes = graph.axes(begin, self.edges)
        if axes is None:
            return rank
        x, margin, short = axes
        d, n = x.shape
        left = rank.new_empty(len(rank) // 4)
        count = torch.zeros(1, dtype=torch.int64, device=x.device)
        kernels.nearby_members[(n,)](
            x, graph.near, graph.near_rank, graph.ptr, graph.degree.bit_length(),
            left, count, len(left), n, d, begin, self.edges, margin, short, num_warps=1)
        found = int(count)
        return left[:found].sort().values if found <= len(left) else rank

    def _links(self, rank: Tensor) -> Tensor:
        """Whether each edge has a nonempty link."""
        graph, block = self.graph, 64
        found = torch.empty(len(rank), dtype=torch.int8, device=rank.device)
        kernels.closes_triangle[(triton.cdiv(len(rank), block),)](
            rank, graph.place, graph.i, graph.j, graph.near, graph.near_rank,
            *graph.lookup(), found, len(rank),
            BLOCK=block, LOOKUP=len(graph.table) > 0, num_warps=2)
        return found


class MatrixPrefixes:
    """Prefixes of a dense graph. Only the edges of a prefix are listed and sorted."""

    worth_a_trial = True
    incremental = False

    def __init__(self, points: Tensor, cutoff: float, count: int):
        self.points = points
        self.matrix = edges.length_matrix(points, cutoff)
        self.edges = count
        n = len(points)
        generator = torch.Generator(points.device).manual_seed(0)
        sample = torch.randint(n * n, (1 << 18,), device=points.device, generator=generator)
        self.sample = self.matrix.view(-1)[sample].sort().values
        # Sampled entries per edge, which has two of the n^2 entries.
        self.share = 2 * len(sample) / n ** 2

    def count(self, length: float) -> int:
        """Estimated number of edges of at most this length."""
        return int(int(torch.searchsorted(self.sample, length, right=True)) / self.share)

    def quantile(self, count: int) -> float:
        """A length that about ``count`` edges stay below, or more if many are equal."""
        return _next_value(self.sample, int(count * self.share))

    def below(self, limit: float) -> tuple[Graph, int]:
        """A graph and how many of its edges are shorter than ``limit``.

        The edges keep their order if the limit grows.
        """
        graph = build(edges.matrix_tiles(self.matrix, limit), self.points,
                      lambda i, j: self.matrix[i, j])
        return graph, len(graph.length)

    def open_from(self, limit: float) -> tuple[Tensor, Tensor] | None:
        """Open edges from this length on, as pairs and lengths.

        Returns None if the search takes too long.
        """
        n = len(self.matrix)
        width = triton.next_power_of_2(max(n, 32))
        warps = min(32, max(1, width // 256))
        capacity = 32 * n
        pairs = torch.empty((capacity, 2), dtype=torch.int32, device=self.matrix.device)
        count, gave_up = pairs.new_zeros(1), pairs.new_zeros(1)
        kernels.open_candidates[(n,)](
            self.matrix, pairs, count, gave_up, capacity, n, limit,
            WIDTH=width, TRIES=256, num_warps=warps)
        found = int(count)
        if gave_up or found > capacity:
            return None
        pairs = pairs[:found]
        if found:
            link = pairs.new_empty(found)
            kernels.has_link[(found,)](
                self.matrix, pairs, link, n, WIDTH=width, num_warps=warps)
            pairs = pairs[link == 0]
        length, order = self.matrix[pairs[:, 0], pairs[:, 1]].sort(stable=True)
        return pairs[order], length


def _next_value(ascending: Tensor, index: int) -> float:
    """The first value above that at ``index``, or infinity."""
    if index < len(ascending):
        index = int(torch.searchsorted(ascending, ascending[index], right=True))
    return float(ascending[index]) if index < len(ascending) else math.inf


def find_prefixes(points: Tensor, cutoff: float) -> ListPrefixes | MatrixPrefixes | None:
    """The cheaper source of prefixes, or None without any edge."""
    n = len(points)
    if n < 2 or cutoff == 0:
        return None
    if edges.uses_boxes(n):
        # Diagrams do not depend on the names of the points.
        points = points[edges.spatial_order(points)]
    count, tiles = n * (n - 1) // 2, None
    matrix = edges.fits_matrix(points)
    if cutoff < math.inf or not matrix:
        tiles, count, _ = edges.near_tiles(points, cutoff)
    if matrix and count > max(_MATRIX_EDGES, _MATRIX_SHARE * n * n):
        return MatrixPrefixes(points, cutoff, count)
    if tiles is None:
        tiles, count, _ = edges.near_tiles(points, cutoff)
    return ListPrefixes(points, cutoff, tiles) if count else None


def first_limit(source, n: int) -> tuple[float, Tensor, Tensor]:
    """Limit of the first prefix, and the pairs and lengths of all open edges after it."""
    first = _FIRST * n
    if source.worth_a_trial and 2 * first < source.edges:
        limit = source.quantile(first)
        later = source.open_from(limit)
        if later is not None:
            pairs, length = later
            # Classes die soon after the last open edge, so twice as many edges as
            # up to there are a good guess.
            every, most = (
                max(first, 2 * source.count(float(length[-k])) if k <= len(length) else 0)
                for k in (1, int(_LATE * n) + 1))
            count = every if every <= 4 * most else most
            if 2 * count < source.edges:
                limit = max(limit, source.quantile(count))
                keep = length >= limit
                return limit, pairs[keep], length[keep]
    return math.inf, torch.empty((0, 2), dtype=torch.int32), torch.empty(0)


def next_limit(source, limit: float, start: float | None, least: float) -> float:
    """Limit of the next prefix.

    ``start`` is the length of the last edge that starts a class later, and
    ``least`` a guess for the length at which the classes that are left die, or
    infinity if they may not.
    """
    if source.incremental and least == math.inf:
        least = 0.0
    count = 4 * source.count(limit)
    if start is not None:
        count = max(count, 2 * source.count(start))
    if 2 * count >= source.edges:
        return math.inf
    longer = max(source.quantile(count), least)
    # Estimates may be off, but each prefix must be longer than the last one.
    if not limit < longer < source.quantile(source.edges * 9 // 10):
        return math.inf
    return longer
