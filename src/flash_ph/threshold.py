"""Threshold estimation for Rips persistence.

Provides two strategies for choosing ``max_edge_length``:

- ``auto_threshold``: percentile of k-nearest-neighbor distances.
  Produces a threshold that keeps the Rips graph sparse while
  preserving topological features at the chosen scale.

- ``enclosing_radius``: minimum over points of the maximum distance
  to any other point.  Any simplex with diameter > R cannot
  contribute a non-trivial persistence pair (Ripser++ Proposition 4).
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor

from flash_ph.rips import _as_points


@torch.no_grad()
def auto_threshold(
    points,
    k: int = 20,
    percentile: float = 95.0,
    subsample: int | None = None,
) -> float:
    """Estimate Rips threshold from k-NN distance distribution.

    Computes the k-th nearest neighbor distance for each point and
    returns the given percentile.  This produces a threshold that
    keeps the Rips graph sparse (each vertex has ~k neighbors at
    the chosen scale) while preserving most topological features.

    Parameters
    ----------
    points : (n, d) array-like
        Point cloud.  Accepts numpy arrays or PyTorch tensors.
    k : int
        Number of nearest neighbors.  Default 20.
    percentile : float
        Percentile of the k-NN distance distribution.  Default 95.
    subsample : int or None
        If set, randomly subsample this many points before computing
        pairwise distances (reduces O(n^2) cost for large n).

    Returns
    -------
    float
        Estimated threshold (Euclidean distance).

    Notes
    -----
    The default ``k=20`` captures local density scale, which may be much
    smaller than the scale at which global topology lives.  For manifolds
    like the Clifford torus (H1 features die at ~1.23, H2 at ~1.28), use
    ``k >= 50`` or ``enclosing_radius()`` to ensure the threshold is large
    enough to detect all homological features.
    The Rips cutoff is strict. To include distances equal to the returned
    percentile, use math.nextafter(value, math.inf).
    """
    pts = _as_points(points)
    if math.isnan(percentile):
        raise ValueError("percentile cannot be NaN")
    n = pts.shape[0]
    if n <= 1:
        return 0.0

    k = max(1, min(k, n - 1))

    if subsample is not None and subsample >= 2 and subsample < n:
        idx = torch.randperm(n, device=pts.device)[:subsample]
        pts = pts[idx]
        n = pts.shape[0]
        k = max(1, min(k, n - 1))

    percentile = max(0.0, min(100.0, percentile))

    knn_dists = _tiled_knn(pts, k)

    # Return percentile of k-th NN distances
    return float(torch.quantile(knn_dists, percentile / 100.0).item())


@torch.no_grad()
def enclosing_radius(
    points,
    subsample: int | None = None,
) -> float:
    """Compute enclosing radius: min_x max_y d(x, y).

    Any simplex with diameter > R cannot contribute a non-trivial
    persistence pair (Ripser++ Proposition 4). With the strict cutoff,
    choose a threshold above the full radius to include deaths at R.

    Parameters
    ----------
    points : (n, d) array-like
        Point cloud.  Accepts numpy arrays or PyTorch tensors.
    subsample : int or None
        If set, randomly subsample this many points before computing
        pairwise distances (reduces O(n^2) cost for large n).
        The result is an approximation.

    Returns
    -------
    float
        Enclosing radius (Euclidean distance).
    """
    pts = _as_points(points)
    n = pts.shape[0]
    if n <= 1:
        return 0.0

    if subsample is not None and subsample >= 2 and subsample < n:
        idx = torch.randperm(n, device=pts.device)[:subsample]
        pts = pts[idx]

    # Tiled max-distance computation
    r = _tiled_enclosing_radius(pts)
    return float(r)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _tile_distances(x: Tensor, y: Tensor) -> Tensor:
    if x.is_cuda:
        # CUDA cdist reduces coordinates in a tree. Even a one-ulp difference
        # can change which edges pass the strict filtration cutoff.
        from flash_ph.edges import tile_distances

        with torch.cuda.device(x.device):
            return tile_distances(x, y)

    if x.device.type == "cpu":
        # Some CPU builds of cdist contract a multiply and add, changing
        # the last bit even when coordinates are visited in order.
        a = np.ascontiguousarray(x.numpy(force=True).T, dtype=np.float64)
        b = np.ascontiguousarray(y.numpy(force=True).T, dtype=np.float64)
        out = np.empty((len(x), len(y)), dtype=np.float64)
        if out.size < 256 * 256:
            # Avoid a JIT compilation for small point clouds.
            out.fill(0.0)
            for u, v in zip(a, b):
                out += np.square(u[:, None] - v[None, :])
            np.sqrt(out, out=out)
        else:
            from flash_ph._numba_utils import _distance_tile

            _distance_tile(a, b, out)
        return torch.from_numpy(out)

    # The matrix-product identity loses small distances at large offsets.
    return torch.cdist(
        x.double(), y.double(), compute_mode="donot_use_mm_for_euclid_dist",
    )


def _tiled_knn(pts: Tensor, k: int, tile: int = 4096) -> Tensor:
    """Compute k-th nearest neighbor distance per point in tiles.

    Workspace is O(tile^2 + tile * (d + min(k, n-k))) plus the n outputs.
    Each query block maintains its own running candidates across target blocks.
    Returns (n,) tensor of k-th NN Euclidean distances.
    """
    n = pts.shape[0]
    kth = pts.new_empty(n, dtype=torch.float64)
    # When k is large, keep the n-k farthest of the n-1 other points.
    largest = k > n - k
    width = n - k if largest else k
    pad = -math.inf if largest else math.inf
    for i in range(0, n, tile):
        query = pts[i:i + tile]
        best = None
        for j in range(0, n, tile):
            dist = _tile_distances(query, pts[j:j + tile])
            if i == j:
                dist.fill_diagonal_(pad)
            part = dist.topk(min(width, dist.size(1)), dim=1,
                             largest=largest, sorted=False).values
            del dist
            if best is None:
                best = part
            else:
                merged = torch.cat((best, part), 1)
                best = merged.topk(min(width, merged.size(1)), dim=1,
                                   largest=largest, sorted=False).values
                del merged
        kth[i:i + tile] = best.amin(1) if largest else best.amax(1)
    return kth


def _tiled_enclosing_radius(pts: Tensor, tile: int = 4096) -> float:
    """Compute min_x max_y d(x, y) using each off-diagonal tile once."""
    n = len(pts)
    max_dists = pts.new_zeros(n, dtype=torch.float64)
    for i in range(0, n, tile):
        a = slice(i, i + tile)
        for j in range(i, n, tile):
            b = slice(j, j + tile)
            dist = _tile_distances(pts[a], pts[b])
            max_dists[a] = torch.maximum(max_dists[a], dist.amax(1))
            if i != j:
                max_dists[b] = torch.maximum(max_dists[b], dist.amax(0))
            del dist
    return float(max_dists.amin().item())
