"""Triangles left out of the H1 coboundary matrix on CUDA."""
import numpy as np
import pytest
import torch

from flash_ph import rips_persistence
from flash_ph import reduce_h1_gpu as native
from flash_ph.boruvka import spanning_forest
from flash_ph.rips import rips_filtration

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _cloud(kind, n, seed):
    rng = np.random.default_rng(seed)
    if kind == "grid":  # many edges of equal length, and repeated points
        x = rng.integers(0, 4, (n, 3))
    elif kind == "circle":
        a = rng.random(n) * 2 * np.pi
        x = np.c_[np.cos(a), np.sin(a)] + .05 * rng.normal(size=(n, 2))
    else:
        x = rng.random((n, int(kind)))
    return torch.from_numpy(x.astype(np.float32)).cuda()


def _triangles(f):
    """Every triangle in filtration order: its key, its edges, and whether to keep it."""
    edges = list(zip(f.edge_i.tolist(), f.edge_j.tolist()))
    rank = {frozenset(e): r for r, e in enumerate(edges)}

    def earlier(a, b, e):
        return rank.get(frozenset((a, b)), len(edges)) < e

    out = []
    for e, (i, j) in enumerate(edges):
        link = [x for x in range(f.n)
                if x not in (i, j) and earlier(i, x, e) and earlier(j, x, e)]
        for x in link:
            keep = not any(y < x and earlier(x, y, e) for y in link)
            faces = (e, rank[frozenset((i, x))], rank[frozenset((j, x))])
            out.append(((e << 32) | x, faces, keep))
    return out


CLOUDS = [("2", 40, .5), ("3", 30, .8), ("6", 30, 1.), ("grid", 35, 1.8), ("circle", 30, 3.)]


@pytest.mark.parametrize("tile", [1, 50, 1 << 24])
@pytest.mark.parametrize("kind,n,r", CLOUDS)
def test_only_triangles_without_an_earlier_neighbour_remain(monkeypatch, kind, n, r, tile):
    monkeypatch.setattr(native, "_TILE_ROWS", tile)
    f = rips_filtration(_cloud(kind, n, 0), r)
    triangles = _triangles(f)
    kept = [key for key, _, keep in triangles if keep]
    assert 0 < len(kept) < len(triangles)
    assert native._possible_pivots(f).tolist() == kept


@pytest.mark.parametrize("kind,n,r", CLOUDS)
def test_dropped_boundaries_are_sums_of_earlier_ones(kind, n, r):
    """This is why a dropped row can never hold a pivot."""
    f = rips_filtration(_cloud(kind, n, 1), r)
    basis = {}
    for _, faces, keep in _triangles(f):
        boundary = sum(1 << e for e in faces)
        while boundary and boundary.bit_length() in basis:
            boundary ^= basis[boundary.bit_length()]
        assert keep or not boundary
        if boundary:
            basis[boundary.bit_length()] = boundary


@pytest.mark.parametrize("backend", ["auto", "gpu"])
@pytest.mark.parametrize("kind,n,r", [
    ("2", 1500, .12), ("5", 400, .6), ("20", 300, 1.6), ("grid", 60, 9.), ("circle", 200, 9.),
])
def test_diagrams_match_giotto(kind, n, r, backend):
    x = _cloud(kind, n, 2)
    f = rips_filtration(x, r)
    forest = spanning_forest(f.edge_i, f.edge_j, f.n)
    expected = rips_persistence(x, r, backend="giotto")[1]
    actual = native.rips_h1_gpu_native(f, f.n, forest, r, x.device, backend=backend)
    assert sorted(actual.tolist()) == sorted(expected.tolist())


def _no_giotto(monkeypatch):
    from flash_ph import persistence

    monkeypatch.setattr(persistence, "_giotto_diagrams",
                        lambda *a, **k: pytest.fail("unexpected giotto-ph fallback"))


def test_dense_graphs_are_reduced_natively(monkeypatch):
    # The loop survives to the cutoff, so H1 cannot stop early.
    from flash_ph.kernels.links import Links

    x = _cloud("circle", 700, 3)
    assert Links(rips_filtration(x, 1.5)).offsets()[-1] > 10_000_000
    expected = rips_persistence(x, 1.5, backend="giotto")[1]
    assert expected[:, 1].isinf().sum() == 1
    _no_giotto(monkeypatch)
    assert torch.equal(rips_persistence(x, 1.5)[1], expected)


def test_graphs_too_wide_for_the_collapse_are_reduced_natively(monkeypatch):
    from flash_ph.kernels import collapse

    x = _cloud("3", 300, 4)
    expected = rips_persistence(x, .4, backend="giotto")[1]
    monkeypatch.setattr(collapse, "_MAX_WIDTH", 1)
    assert collapse.collapse_edges(rips_filtration(x, .4)) is None
    _no_giotto(monkeypatch)
    assert torch.equal(rips_persistence(x, .4)[1], expected)


def test_a_full_device_falls_back_or_raises(monkeypatch):
    x = _cloud("5", 200, 5)
    f = rips_filtration(x, .7)
    forest = spanning_forest(f.edge_i, f.edge_j, f.n)
    args = (f, f.n, forest, .7, x.device)
    monkeypatch.setattr(native, "_row_budget", lambda device: 0)
    assert native.rips_h1_gpu_native(*args, fallback=lambda: "giotto") == "giotto"
    with pytest.raises(MemoryError):
        native.rips_h1_gpu_native(*args, backend="gpu")


def test_graphs_without_triangles_keep_their_loops():
    x = torch.tensor([[0., 0.], [1., 0.], [1., 1.], [0., 1.], [9., 9.]], device="cuda")
    assert rips_persistence(x, 1.2)[1].tolist() == [[1., float("inf")]]
    assert len(rips_persistence(x, .5)[1]) == 0
