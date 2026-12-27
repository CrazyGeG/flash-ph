"""Neighbour lists of a Rips graph for H0 and H1 on CUDA.

Only the edge lengths are sorted globally. The bits of the tiles give each
position in the lists by vertex, and each list is sorted by rank on its own.
"""
from __future__ import annotations

import math
from typing import Callable, NamedTuple

import torch
from torch import Tensor
import triton

from flash_ph.edges import Tiles, check_count, tile_pairs
from flash_ph.kernels import tiles as kernels

# Longest neighbour lists for each kernel that sorts them.
_ROWS = (64, 128, 256, 512, 1024, 2048, 4096)


class Graph(NamedTuple):
    """Edges in filtration order, named by rank, with two orders of neighbours.

    Row e of ``edge`` is (a, b, start, size). End a of edge ab has at most as many
    earlier neighbours as b. They are the ``size`` entries from ``start`` on of
    ``near`` and ``near_rank``, which hold the lists of all vertices by rank.
    ``vertex`` and ``rank`` hold them by vertex, both with row pointers ``ptr``.
    ``order`` has the edges in tile order, which keeps memory accesses local,
    and ``order_size`` their sizes. Pairs that are no edges may follow the edges.
    """
    n: int
    length: Tensor
    edge: Tensor
    ptr: Tensor
    vertex: Tensor
    rank: Tensor
    near: Tensor
    near_rank: Tensor
    order: Tensor
    order_size: Tensor
    degree: int


def build(tiles: Tiles, n: int, lengths: Callable[[Tensor, Tensor], Tensor]) -> Graph:
    """Graph of the marked pairs with a finite length."""
    i, j = tile_pairs(tiles)
    E, device = len(i), i.device
    check_count(E)
    value, order = lengths(i, j).sort(stable=True)
    rank = i.new_empty(E)
    rank[order] = torch.arange(E, dtype=torch.int32, device=device)
    del order

    blocks = triton.cdiv(n, 32)
    block_i, block_j = tiles.i.long(), tiles.j.long()
    key = torch.stack((block_j * blocks + block_i, block_i * blocks + block_j), dim=1)
    # On the diagonal, columns come first. They hold the smaller neighbours.
    key, sides = key.flatten().sort(stable=True)
    first = torch.searchsorted(key, torch.arange(blocks + 1, device=device) * blocks)
    offset = i.new_empty((len(key), 32))
    ptr = i.new_zeros(32 * blocks + 1)
    kernels.row_offsets[(blocks,)](tiles.counts, sides, first, offset, ptr[1:], CHUNK=32)
    degree, rows = ptr[1:].sort()
    rows = rows.int()
    widest = int(degree[-1])
    torch.cumsum(ptr, 0, dtype=torch.int32, out=ptr)

    start = (tiles.size.cumsum(0) - tiles.size).int()
    vertex, by_vertex, slot, near, near_rank, place = (i.new_empty(2 * E) for _ in range(6))
    kernels.neighbours[(len(start),)](
        tiles.i, tiles.j, tiles.bits, start, offset, ptr, rank, vertex, by_vertex, slot)
    if widest <= _ROWS[-1]:
        stops = torch.searchsorted(degree, degree.new_tensor((0, *_ROWS)), right=True).tolist()
        for width, begin, end in zip(_ROWS, stops, stops[1:]):
            if begin < end:
                kernels.sort_rows[(end - begin,)](
                    rows[begin:end], ptr, vertex, by_vertex, near, near_rank, place,
                    WIDTH=width, num_warps=min(32, width // 64))
    else:
        row = torch.repeat_interleave(ptr.diff().long())
        key, by = ((row << 32) | by_vertex).sort()
        near.copy_(vertex[by])
        near_rank.copy_(key & 0xFFFFFFFF)
        place[by] = (torch.arange(2 * E, device=device) - ptr[row]).int()
    edge, size = i.new_empty((E, 4)), i.new_empty(E)
    kernels.orient[(triton.cdiv(E, 256),)](
        i, j, rank, slot, place, ptr, edge, size, E, BLOCK=256)
    edges = int(torch.searchsorted(value, math.inf))
    return Graph(n, value[:edges], edge, ptr[:n + 1], vertex, by_vertex, near, near_rank,
                 rank, size, widest)
