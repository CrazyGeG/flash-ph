"""Minimum spanning forests for H0, and the pairs of points and edges."""
from __future__ import annotations

import torch
from torch import Tensor

# From so many edges on, the graphics card is faster than one CPU thread, if there are
# also many points or even more edges.
_EDGES = 32_000, 200_000
_POINTS = 4096
_BLOCK = 256


def spanning_forest(edge_i: Tensor, edge_j: Tensor, n: int) -> Tensor:
    """Sorted int64 ranks of the minimum spanning forest of rank-ordered edges."""
    E = len(edge_i)
    if edge_i.is_cuda and E >= _EDGES[0] and (n >= _POINTS or E >= _EDGES[1]):
        with torch.cuda.device(edge_i.device):
            joins = _boruvka(edge_i.contiguous(), edge_j.contiguous(), n)
        if joins is not None:
            return joins
    from flash_ph._numba_utils import _spanning_forest

    ends = torch.stack((edge_i, edge_j)).cpu().numpy()
    return torch.from_numpy(_spanning_forest(ends[0], ends[1], n)).to(edge_i.device)


def _boruvka(i: Tensor, j: Tensor, n: int) -> Tensor | None:
    """In each round, all components join along their first edges to others.

    None if a component would be reached along very many edges.
    """
    # Only here, because CPU versions of PyTorch come without Triton.
    import triton
    from flash_ph.kernels import gradient as kernels

    component = torch.arange(n, device=i.device, dtype=torch.int32)
    out = torch.empty_like(component)
    best = i.new_full((n,), torch.iinfo(torch.int64).max, dtype=torch.int64)
    other = torch.empty_like(best)
    status = i.new_zeros(32)
    joins = i.new_zeros(len(i), dtype=torch.bool)
    # The least size of a component that is not complete doubles in each round.
    last = max(1, n.bit_length() - 1)
    for step in range(1, last + 1):
        kernels.choose_edges[(triton.cdiv(len(i), _BLOCK),)](
            i, j, component, best, status, len(i), step, BLOCK=_BLOCK)
        kernels.join_components[(triton.cdiv(n, _BLOCK),)](
            component, best, other, out, joins, status, n, BLOCK=_BLOCK)
        component, out, best, other = out, component, other, best
        if step in (7, 10, last):
            long, *active = status.tolist()
            if long:
                return None
            if not active[step - 1]:
                break
    return joins.nonzero()[:, 0]


def _merge_roots(parent: Tensor, u: Tensor, v: Tensor) -> Tensor:
    """Contract edges between current roots, retaining the least vertex."""
    # Multiple edges can hook the same root. Retry any still crossing after
    # pointer jumping. Every nonempty round strictly decreases the root count.
    while True:
        parent.scatter_reduce_(0, torch.maximum(u, v), torch.minimum(u, v),
                               reduce="amin")
        while True:
            jump = parent[parent]
            if torch.equal(jump, parent):
                break
            parent = jump
        u, v = parent[u], parent[v]
        if torch.equal(u, v):
            return parent


def forest_death_ranks(edge_i: Tensor, edge_j: Tensor, mst: Tensor, n: int) -> Tensor:
    """Pair vertices with rank-ordered forest edges by the elder rule.

    Split the edge order into progressively smaller power-of-two ranges.
    On entry to each level, endpoints name the oldest vertices after all
    edges before their range. Contract the left halves for the right halves
    only. A range offset keeps independent contractions in one device pass.
    At singleton ranges, the larger endpoint dies at that edge.
    """
    deaths = torch.full((n,), -1, dtype=torch.long, device=mst.device)
    if not mst.numel():
        return deaths
    ends = torch.stack((edge_i[mst], edge_j[mst])).long()
    # If every higher vertex occurs once, all edges already point from
    # a distinct surviving component to an older one.
    if ends[1].unique().numel() == mst.numel():
        deaths[ends[1]] = mst
        return deaths

    pos = torch.arange(mst.numel(), device=mst.device)
    for bit in reversed(range((mst.numel() - 1).bit_length())):
        offset = (pos >> (bit + 1)) * n
        left = (pos & (1 << bit)) == 0
        nodes, ids = torch.unique(ends + offset, sorted=True, return_inverse=True)
        u, v = ids[:, left]
        roots = _merge_roots(torch.arange(len(nodes), device=mst.device), u, v)
        ends = torch.where(left, ends, nodes[roots[ids]] - offset)
    deaths[torch.maximum(ends[0], ends[1])] = mst
    return deaths
