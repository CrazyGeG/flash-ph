"""GPU-native H1 persistence reduction for Rips complexes.

Pipeline (cohomology approach — columns = edges, cofacets = triangles):
1. Triton triangle enumeration → all triangles with max_edge_rank
2. GPU face rank lookup → triangle face edge ranks
3. GPU cofacet CSR construction → edge-to-triangle adjacency
4. GPU apparent pair pre-detection (scatter-max + vectorized comparison)
5. Cohomology reduction of the residual columns on the CPU
6. Assembly → H1 persistence diagram

Uses cohomology (Ripser convention): process edges in reverse filtration
order, pivot = SMALLEST cofacet. This processes E edge columns instead of T
triangle columns, and most of them are apparent pairs.

Diagrams reduce the residual columns with a bit-tree working column. The cost
depends on the topology and no static metric predicts it, so ``backend='auto'``
stops after a fixed amount of work per edge and falls back to giotto-ph.
Simplex pair queries use the merge-based Numba reducer without a limit.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from flash_ph._limits import MAX_TRIANGLES, TriangleLimitExceeded
from flash_ph.kernels.triangle_kernel import triangle_enumerate
from flash_ph.persistence import SimplexPairs, _VALID_BACKENDS, _edge_vertices
from flash_ph.rips import RipsFiltration


# ---------------------------------------------------------------------------
# Adaptive backend constants
# ---------------------------------------------------------------------------

# Entries added per edge before 'auto' switches to giotto-ph. Random clouds in
# 5 to 50 dimensions needed fewer than 60 before rows were dropped.
_MAX_WORK_PER_EDGE = 200
# Triangles scanned at once on CUDA. Only possible pivots are kept.
_TILE_ROWS = 1 << 24
# Peak device memory of the coboundary table.
_BYTES_PER_ROW = 200


def _row_budget(device: torch.device) -> int:
    """Rows of the coboundary table that fit in free device memory."""
    cached = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    free = torch.cuda.mem_get_info(device)[0] + cached
    return min(torch.iinfo(torch.int32).max, free // _BYTES_PER_ROW)


def _possible_pivots(filt: RipsFiltration) -> Tensor:
    """Triangles that may end an H1 class, as sorted (last edge, vertex) keys.

    Let ij be the last edge of triangle ijx, and let y < x be another vertex of
    its link. If edge xy comes before ij, tetrahedron ijxy writes the boundary
    of ijx as the sum of those of ijy, ixy and jxy. All three come earlier, and
    a coboundary that contains ijx contains one of them. Its first triangle, the
    pivot, is therefore never ijx. The first triangle of each link remains.

    Koyama et al. (arXiv:2307.16333, Theorem 4.1) keep one triangle for each
    connected component of the link. This test keeps those and a few more.
    """
    from flash_ph.kernels.links import Links

    links = Links(filt)
    return torch.cat([links.empty] + [
        tile.triangles[tile.first() < 0] for tile in links.tiles(_TILE_ROWS)
    ])


def _reduce_possible_pivots(filt: RipsFiltration, mst_idx: Tensor, max_work: int):
    """H1 diagram on CUDA, or None if a limit is hit.

    Rows that cannot hold a pivot are left out of the coboundary matrix. Each
    working column keeps its first nonzero row, so all pairs stay the same.
    """
    from flash_ph import _numba_utils
    from flash_ph._bit_tree import reduce_columns
    from flash_ph.gpu_pairs import Boundaries

    keys = _possible_pivots(filt)
    E, R, device = filt.edge_i.numel(), keys.numel(), keys.device
    if R > _row_budget(device):
        return None
    last = keys >> 32
    row = torch.arange(R, device=device)
    entries = (Boundaries(filt).triangles(keys) << 32 | row[:, None]).flatten()
    entries = entries.sort().values
    offsets = torch.searchsorted(entries, torch.arange(E + 1, device=device) << 32)

    # An edge with a nonempty link is apparent. Its pivot is the first triangle.
    first = torch.ones(R, dtype=torch.bool, device=device)
    first[1:] = last[1:] != last[:-1]
    owner = torch.where(first, last, -1).int()
    births = torch.ones(E, dtype=torch.bool, device=device)
    births[mst_idx] = False
    births[last] = False
    births = births.nonzero()[:, 0].flip(0)

    pivots, status = reduce_columns(
        births.cpu().numpy(), offsets.cpu().numpy(), entries.int().cpu().numpy(),
        owner.cpu().numpy(), max_work, _numba_utils.MAX_POOL_ENTRIES,
    )
    if status:
        return None
    pivots = torch.from_numpy(pivots).to(device)
    finite = pivots >= 0
    birth = filt.edge_dist[births]
    death = torch.full_like(birth, float('inf'))
    death[finite] = filt.edge_dist[last[pivots[finite]]]
    h1 = torch.stack([birth, death], dim=1)[birth < death]
    return h1[h1[:, 0].argsort(stable=True)]


def _ranked_triangles(filt: RipsFiltration, **limits):
    v0, v1, v2, max_ranks = triangle_enumerate(
        filt.edge_i, filt.edge_j, filt.vert_adj_ptr, filt.vert_adj_idx,
        filt.vert_adj_rank, filt.edge_i.numel(), **limits,
    )
    vertices = (v0, v1, v2)
    # Triangles with the same last edge are in colex order when sorted by their
    # third vertex. The colex index itself overflows int64 at 2,097,154 vertices.
    third = v0.long() + v1 + v2 - filt.edge_i[max_ranks] - filt.edge_j[max_ranks]
    return vertices, max_ranks, (max_ranks.long() << 32 | third).argsort()


def _h1_apparent_pairs(filt: RipsFiltration) -> SimplexPairs:
    from flash_ph.kernels.apparent_pair_kernel import apparent_pair_scan

    # A triangle's last edge cannot be in the forest. Scan every edge
    # without building the forest or allocating and sorting all triangles.
    # The smallest qualifying witness is first in colex for a fixed edge.
    ranks = torch.arange(filt.edge_i.numel(), dtype=torch.int32, device=filt.edge_i.device)
    ptr = filt.vert_adj_ptr
    degree = int((ptr[1:] - ptr[:-1]).max().item()) if ranks.numel() else 0
    mask, witness = apparent_pair_scan(
        filt.edge_i, filt.edge_j, ranks, ptr, filt.vert_adj_idx, filt.vert_adj_rank,
        degree, return_witness=True,
    )
    mask = mask.bool()
    edges = _edge_vertices(filt, ranks[mask])
    triangles = torch.cat((edges, witness[mask, None].int()), dim=1)
    return SimplexPairs(edges, triangles.sort(dim=1).values)


def _h1_simplex_pairs(
    filt: RipsFiltration, triangles: tuple[Tensor, Tensor, Tensor],
    birth_ranks: Tensor, triangle_rows: Tensor, essential_ranks: Tensor,
) -> SimplexPairs:
    ranks = torch.cat((birth_ranks, essential_ranks))
    deaths = torch.full(
        (ranks.numel(), 3), -1, dtype=torch.int32, device=ranks.device,
    )
    deaths[:triangle_rows.numel()] = torch.stack(
        [v[triangle_rows] for v in triangles], dim=1,
    )
    order = ranks.argsort()
    return SimplexPairs(_edge_vertices(filt, ranks[order]), deaths[order])


# ---------------------------------------------------------------------------
# Face rank lookup (GPU)
# ---------------------------------------------------------------------------

def _lookup_face_ranks_gpu(
    tri_v0: Tensor, tri_v1: Tensor, tri_v2: Tensor,
    edge_i: Tensor, edge_j: Tensor, n: int,
) -> Tensor:
    """Look up edge ranks for all triangle face edges.

    Uses packed (i*n + j) keys and searchsorted for O(E log E + 3T log E).

    Returns
    -------
    face_ranks : (T, 3) int32 — face edge ranks, sorted ascending per row
    """
    T = tri_v0.shape[0]
    E = edge_i.shape[0]
    device = tri_v0.device

    if T == 0:
        return torch.empty(0, 3, dtype=torch.int32, device=device)

    # Pack edge endpoints as unique int64 keys
    edge_key = edge_i.long() * n + edge_j.long()
    sorted_key, sort_perm = edge_key.sort()

    # Build face edge keys: (v0,v1), (v0,v2), (v1,v2) per triangle
    v0, v1, v2 = tri_v0.long(), tri_v1.long(), tri_v2.long()
    face_keys = torch.stack([v0 * n + v1, v0 * n + v2, v1 * n + v2], dim=1)
    face_keys_flat = face_keys.reshape(-1)

    # Binary search in sorted edge keys
    positions = torch.searchsorted(sorted_key, face_keys_flat)
    positions = positions.clamp(max=E - 1)

    # Map sorted position → original edge rank
    face_ranks_flat = sort_perm[positions].to(torch.int32)

    return face_ranks_flat.reshape(T, 3).sort(dim=1).values


# ---------------------------------------------------------------------------
# Cofacet CSR construction (GPU)
# ---------------------------------------------------------------------------

def _build_cofacet_csr_h1(
    face_ranks: Tensor, tri_global_rank: Tensor, E: int, T: int,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Build edge → triangle cofacet CSR on GPU.

    For each edge (column), lists the global ranks of triangles containing
    that edge, sorted ascending within each edge.

    Parameters
    ----------
    face_ranks : (T, 3) int32 — face edge ranks per triangle
    tri_global_rank : (T,) int32 — global rank of each triangle
    E : int — number of edges
    T : int — number of triangles

    Returns
    -------
    cofacet_offsets : (E+1,) int32 — CSR pointers
    cofacet_ranks : (3*T,) int32 — triangle global ranks, sorted per edge
    """
    if T == 0:
        return (torch.zeros(E + 1, dtype=torch.int32, device=device),
                torch.empty(0, dtype=torch.int32, device=device))

    # Expand: 3 entries per triangle (edge_rank, triangle_global_rank)
    tri_idx = torch.arange(T, device=device).unsqueeze(1).expand(-1, 3)
    tri_idx = tri_idx.reshape(-1)
    edge_flat = face_ranks.reshape(-1).long()
    # Sort by edge, then by triangle.
    key = (edge_flat << 32 | tri_global_rank[tri_idx]).sort().values
    del tri_idx, edge_flat
    cofacet_data = (key & 0xFFFFFFFF).to(torch.int32)
    offsets = torch.searchsorted(
        key, torch.arange(E + 1, device=device) << 32).to(torch.int32)

    return offsets, cofacet_data


# ---------------------------------------------------------------------------
# GPU apparent pair pre-detection
# ---------------------------------------------------------------------------

def _gpu_apparent_pair_predetect(
    col_ranks: Tensor,
    cofacet_offsets: Tensor,
    cofacet_ranks: Tensor,
    skip_mask: Tensor,
    rank_to_filt: Tensor,
    total: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Compute cofacet_max_face_rank, detect apparent pairs, extract results.

    Replicates steps 1–3 of ``_general_cohomology_reduce_gpu_prepass``
    so that the fallback decision can be made *before* Numba reduction.

    Returns
    -------
    cof_max_face : (total,) int32 — scatter-max face rank per simplex
    is_apparent : (K,) bool — apparent pair mask
    ap_births : (A,) int32 — apparent pair birth ranks (positive persistence)
    ap_deaths : (A,) int32 — apparent pair death ranks (positive persistence)
    ap_pivots : (A',) int32 — ALL apparent pair pivots (for merge)
    """
    dev = col_ranks.device
    K = col_ranks.shape[0]
    n_cof = cofacet_ranks.shape[0]

    rank_to_filt_gpu = rank_to_filt.to(dev)

    # --- scatter-max: cofacet_max_face_rank ---
    entry_idx = torch.arange(n_cof, device=dev)
    parent_face = torch.searchsorted(
        cofacet_offsets[1:].long(), entry_idx, right=True,
    )
    face_ranks_expanded = col_ranks[parent_face].clone()
    face_ranks_expanded[skip_mask[parent_face]] = -1

    cof_max_face = torch.full((total,), -1, dtype=torch.int32, device=dev)
    cof_max_face.scatter_reduce_(
        0, cofacet_ranks.long(), face_ranks_expanded, reduce='amax',
    )

    # --- vectorized apparent pair detection ---
    counts = (cofacet_offsets[1:] - cofacet_offsets[:-1]).long()
    has_cofacets = counts > 0

    youngest_cof = torch.zeros(K, dtype=torch.int32, device=dev)
    has_cof_idx = has_cofacets.nonzero(as_tuple=True)[0]
    if has_cof_idx.numel() > 0:
        youngest_cof[has_cof_idx] = cofacet_ranks[
            cofacet_offsets[has_cof_idx].long()
        ]

    is_apparent = (
        has_cofacets & ~skip_mask
        & (cof_max_face[youngest_cof.long()] == col_ranks)
    )

    # --- extract apparent pair results ---
    ap_col_ranks = col_ranks[is_apparent]
    ap_pivots_all = youngest_cof[is_apparent]
    pos_pers = (rank_to_filt_gpu[ap_pivots_all.long()]
                > rank_to_filt_gpu[ap_col_ranks.long()])
    ap_births = ap_col_ranks[pos_pers]
    ap_deaths = ap_pivots_all[pos_pers]

    return cof_max_face, is_apparent, ap_births, ap_deaths, ap_pivots_all


def _fallback_giotto_h1(filt, n, max_edge_length, device):
    """Fall back to giotto-ph C++ reduction for H1.

    Reuses the existing ``_rips_h1h2_giotto`` path which builds a COO
    sparse distance matrix from GPU-enumerated edges and calls
    ``gph.ripser_parallel`` with edge collapse.
    """
    from flash_ph.persistence import _rips_h1h2_giotto
    diagrams = _rips_h1h2_giotto(filt, n, 1, max_edge_length, device)
    return diagrams[0]


# ---------------------------------------------------------------------------
# CPU transfer + Numba pool setup (inlined from gpu_prepass steps 4-5)
# ---------------------------------------------------------------------------

def _prepare_numba_state(
    col_ranks: Tensor,
    cofacet_offsets: Tensor,
    cofacet_ranks: Tensor,
    skip_mask: Tensor,
    rank_to_filt: Tensor,
    cof_max_face: Tensor,
    is_apparent: Tensor,
):
    """Transfer GPU tensors to CPU and prepopulate Numba hash map + pool.

    Returns numpy arrays ready for ``_general_cohomology_reduce_v2``.
    """
    from flash_ph._numba_utils import (
        _prepopulate_apparent_pool, MAX_POOL_ENTRIES,
    )

    K = col_ranks.shape[0]

    # Extend skip mask with apparent pairs
    extended_skip = skip_mask.clone()
    extended_skip[is_apparent] = True

    # Transfer to CPU
    col_np = col_ranks.cpu().to(torch.int32).numpy()
    off_np = cofacet_offsets.cpu().to(torch.int32).numpy()
    cof_np = cofacet_ranks.cpu().to(torch.int32).numpy()
    skip_np = extended_skip.cpu().numpy().astype(np.bool_)
    r2f_np = rank_to_filt.cpu().float().numpy()
    cmf_np = cof_max_face.cpu().to(torch.int32).numpy()

    # Apparent pair indices for pool prepopulation
    ap_indices_np = (
        is_apparent.cpu().nonzero(as_tuple=True)[0].to(torch.int32).numpy()
    )

    # Hash map sizing
    hm_cap = max(K * 4, 64)
    p = 1
    while p < hm_cap:
        p *= 2
    hm_cap = p
    hm_keys = np.full(hm_cap, np.int64(-1))
    hm_vals = np.full(hm_cap, np.int64(-1))

    # Pool sizing
    total_cofacets = int(off_np[K]) if K > 0 else 0
    pool_cap = min(max(total_cofacets * 2, K * 16, 100000), MAX_POOL_ENTRIES)
    pool_data = np.empty(pool_cap, dtype=np.int32)
    piv_start = np.empty(K, dtype=np.int64)
    piv_length = np.empty(K, dtype=np.int32)

    # Prepopulate with apparent pair columns
    pool_ptr, num_piv = _prepopulate_apparent_pool(
        ap_indices_np, off_np, cof_np,
        hm_keys, hm_vals, hm_cap,
        pool_data, piv_start, piv_length, 0, 0,
    )

    return (col_np, off_np, cof_np, skip_np, r2f_np, cmf_np,
            hm_keys, hm_vals, hm_cap,
            pool_data, piv_start, piv_length, pool_ptr, num_piv)


# ---------------------------------------------------------------------------
# Residual column reduction
# ---------------------------------------------------------------------------

def _reduce_diagram(
    cofacet_offsets, cofacet_ranks, skip_mask, is_apparent, ap_ranks, ap_pivots,
    rank_to_filt, max_work,
):
    """Return (births, deaths, essential births), or None if a limit is hit."""
    from flash_ph import _numba_utils
    from flash_ph._bit_tree import reduce_columns

    E = skip_mask.numel()
    T = rank_to_filt.numel() - E
    owner = torch.full((T,), -1, dtype=torch.int32, device=skip_mask.device)
    owner[ap_pivots.long() - E] = ap_ranks
    residual = (~(is_apparent | skip_mask)).nonzero().flatten().flip(0)
    pivots, status = reduce_columns(
        residual.cpu().numpy(), cofacet_offsets.cpu().numpy(),
        (cofacet_ranks - E).cpu().numpy(), owner.cpu().numpy(),
        max_work, _numba_utils.MAX_POOL_ENTRIES,
    )
    if status:
        return None
    pivots = torch.from_numpy(pivots).to(residual.device)
    paired = pivots >= 0
    births, deaths = residual[paired], pivots[paired] + E
    positive = rank_to_filt[deaths] > rank_to_filt[births]
    return births[positive], deaths[positive], residual[~paired]


def _reduce_full(
    col_np, off_np, cof_np, skip_np, r2f_np, cmf_np,
    hm_keys, hm_vals, hm_cap,
    pool_data, piv_start, piv_length, pool_ptr, num_piv,
    return_all_pairs=False,
):
    """Run full Numba reduction without budget monitoring."""
    from flash_ph.cohomology_general import (
        _general_cohomology_reduce_v2,
    )
    col_order = np.argsort(col_np)[::-1].copy()
    pb, pd, eb, _, _, _ = _general_cohomology_reduce_v2(
        col_np, off_np, cof_np, skip_np, r2f_np, cmf_np,
        hm_keys, hm_vals, hm_cap,
        pool_data, piv_start, piv_length, pool_ptr, num_piv,
        col_order, return_all_pairs=return_all_pairs,
    )
    return (pb, pd, eb)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def rips_h1_gpu_native(
    filt, n, mst_idx, max_edge_length, device, backend='auto', *,
    return_all_pairs=False, fallback=None,
):
    """GPU-native H1 persistence for Rips complexes (with adaptive fallback).

    Uses cohomology reduction: columns = edges, cofacets = triangles.
    Pre-computes apparent pairs on GPU, then reduces the residual columns on
    the CPU, within a work limit if ``backend`` is ``'auto'``. Diagrams on CUDA
    leave out triangles that can never be pivots.

    Parameters
    ----------
    filt : RipsFiltration
    n : int — number of points
    mst_idx : Tensor — MST edge indices (from gpu_boruvka_mst)
    max_edge_length : float — threshold for giotto-ph fallback
    device : torch.device
    backend : str
        ``'auto'`` (default) — limit the residual work, and the triangle count
        on CPU.
        ``'gpu'`` — always use the native reducer, without a work limit.
        ``'giotto'`` — always use giotto-ph C++ reduction.
    return_all_pairs : bool
        Return SimplexPairs including zero-length pairs. Requires the
        native backend (``'gpu'``), including when run on CPU.
    fallback : callable, optional
        Returns the diagram if ``'auto'`` exceeds a limit. The default runs
        giotto-ph on ``filt``.

    Returns
    -------
    H1 persistence diagram, or SimplexPairs in all-pairs mode.
    """
    if backend not in _VALID_BACKENDS:
        raise ValueError(
            f"backend must be one of {_VALID_BACKENDS}, got {backend!r}"
        )

    if return_all_pairs and backend != 'gpu':
        raise ValueError("Simplex pairs require the native backend ('gpu')")

    if fallback is None:
        def fallback():
            return _fallback_giotto_h1(filt, n, max_edge_length, device)

    # Early exit: always use giotto-ph if requested
    if backend == 'giotto':
        return fallback()

    E = filt.edge_i.shape[0]
    edge_i = filt.edge_i
    edge_j = filt.edge_j
    max_work = (_MAX_WORK_PER_EDGE * E if backend == 'auto'
                else torch.iinfo(torch.int64).max)

    if edge_i.is_cuda and not return_all_pairs:
        h1 = _reduce_possible_pivots(filt, mst_idx, max_work)
        if h1 is None:
            if backend == 'gpu':
                raise MemoryError("Native reduction exceeds the available memory")
            return fallback()
        return h1

    # Reuse the count pass on CUDA and in the high-degree Numba path.
    # A collapsed graph cannot supply identities on the original complex.
    # The explicit CPU reducer has no fallback, so host memory is its only bound.
    unlimited = backend == 'gpu' and edge_i.device.type == 'cpu'
    budget = torch.iinfo(torch.int64).max if unlimited else MAX_TRIANGLES
    try:
        triangles, tri_max_rank, tri_sort_perm = _ranked_triangles(
            filt, max_triangles=budget)
    except TriangleLimitExceeded:
        if backend != 'auto':
            raise
        return fallback()
    T = tri_max_rank.numel()

    # Edge filtration values
    edge_filt = filt.edge_dist

    # MST mask (skip these edges — they're paired in H0)
    mst_mask = torch.zeros(E, dtype=torch.bool, device=device)
    if mst_idx.numel() > 0:
        mst_mask[mst_idx] = True

    if T == 0:
        # No triangles → all non-MST edges are essential H1
        nonmst_ranks = (~mst_mask).nonzero(as_tuple=True)[0].to(torch.int32)
        if return_all_pairs:
            return _h1_simplex_pairs(
                filt, triangles, nonmst_ranks[:0], tri_sort_perm, nonmst_ranks,
            )
        if nonmst_ranks.numel() == 0:
            return torch.empty(0, 2, dtype=torch.float32, device=device)
        births = edge_filt[nonmst_ranks.long()]
        deaths = torch.full_like(births, float('inf'))
        h1 = torch.stack([births, deaths], dim=1)
        return h1[births.argsort(stable=True)]

    if max(E + T, 3 * T) > torch.iinfo(torch.int32).max:
        raise OverflowError("Native H1 triangle ranks or cofacet offsets exceed int32")
    face_ranks = _lookup_face_ranks_gpu(
        *triangles, edge_i, edge_j, n,
    )

    tri_global_rank = torch.empty(T, dtype=torch.int32, device=device)
    tri_global_rank[tri_sort_perm] = (
        torch.arange(T, dtype=torch.int32, device=device) + E
    )

    # --- Step 4: Build cofacet CSR (edge → triangle global ranks) ---
    cofacet_offsets, cofacet_ranks = _build_cofacet_csr_h1(
        face_ranks, tri_global_rank, E, T, device,
    )

    # --- Step 5: Build rank_to_filt ---
    tri_filt_sorted = edge_filt[tri_max_rank[tri_sort_perm].long()]
    rank_to_filt = torch.cat([edge_filt, tri_filt_sorted])

    # --- Step 6: Build column inputs ---
    col_ranks = torch.arange(E, dtype=torch.int32, device=device)
    skip_mask = mst_mask

    # --- Step 7: GPU apparent pair pre-detection ---
    total = E + T
    cof_max_face, is_apparent, ap_births, ap_deaths, ap_pivots = (
        _gpu_apparent_pair_predetect(
            col_ranks, cofacet_offsets, cofacet_ranks,
            skip_mask, rank_to_filt, total,
        )
    )
    if return_all_pairs:
        ap_births, ap_deaths = col_ranks[is_apparent], ap_pivots

    # --- Step 8: Reduce the residual columns on the CPU ---
    if return_all_pairs:
        numba_state = _prepare_numba_state(
            col_ranks, cofacet_offsets, cofacet_ranks,
            skip_mask, rank_to_filt, cof_max_face, is_apparent,
        )
        births, deaths, ess_births = (
            torch.from_numpy(a).to(device)
            for a in _reduce_full(*numba_state, return_all_pairs=True)
        )
    else:
        result = _reduce_diagram(
            cofacet_offsets, cofacet_ranks, skip_mask, is_apparent,
            col_ranks[is_apparent], ap_pivots, rank_to_filt,
            max_work,
        )
        if result is None:
            if backend == 'gpu':
                raise MemoryError("Native reduction pivot pool exhausted")
            return fallback()
        births, deaths, ess_births = result

    # --- Step 9: Merge apparent and residual pairs ---
    pair_births = torch.cat((ap_births, births))
    pair_deaths = torch.cat((ap_deaths, deaths))

    if return_all_pairs:
        triangle_rows = tri_sort_perm[pair_deaths.long() - E]
        return _h1_simplex_pairs(
            filt, triangles, pair_births, triangle_rows, ess_births,
        )

    # --- Step 10: Convert global ranks → filtration values → H1 diagram ---
    parts = []

    if pair_births.numel() > 0:
        finite_births = rank_to_filt[pair_births.long()]
        finite_deaths = rank_to_filt[pair_deaths.long()]
        parts.append(torch.stack([finite_births, finite_deaths], dim=1))

    if ess_births.numel() > 0:
        ess_birth_filt = rank_to_filt[ess_births.long()]
        ess_death_filt = torch.full_like(ess_birth_filt, float('inf'))
        parts.append(torch.stack([ess_birth_filt, ess_death_filt], dim=1))

    if parts:
        h1 = torch.cat(parts, dim=0)
        h1 = h1[h1[:, 0].argsort(stable=True)]
    else:
        h1 = torch.empty(0, 2, dtype=torch.float32, device=device)

    return h1
