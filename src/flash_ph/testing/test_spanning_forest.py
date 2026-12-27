"""Spanning forests on the CPU and on the graphics card, against Kruskal's algorithm."""
import numpy as np
import pytest
import torch

from flash_ph import boruvka, rips_persistence


def _kruskal(ends, n):
    parent, joins = list(range(n)), []
    for e, (i, j) in enumerate(ends):
        while parent[i] != i:
            i = parent[i]
        while parent[j] != j:
            j = parent[j]
        if i != j:
            parent[max(i, j)] = min(i, j)
            joins.append(e)
    return joins


def _graphs():
    rng = np.random.default_rng(0)
    for n, count in ((1, 0), (2, 1), (7, 3), (50, 40), (50, 400), (3000, 2000), (3000, 9000)):
        yield n, rng.integers(0, n, (count, 2))
    # A chain with ascending edges, one with descending edges, and one that takes all rounds.
    n = 1024
    chain = np.stack((np.arange(n - 1), np.arange(1, n)), 1)
    yield n, chain
    yield n, chain[::-1].copy()
    yield n, np.concatenate([
        np.stack((np.arange(0, n - s, 2 * s), np.arange(s, n, 2 * s)), 1)
        for s in (2 ** k for k in range(10))])


@pytest.mark.parametrize("device", ["cpu", "cuda", "cuda, always"])
def test_forest(monkeypatch, device):
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if device == "cuda, always":
        monkeypatch.setattr(boruvka, "_EDGES", (0, 0))
    for n, ends in _graphs():
        i, j = torch.from_numpy(ends.astype(np.int32)).to(device.split(",")[0]).T
        forest = boruvka.spanning_forest(i, j, n)
        assert forest.dtype == torch.int64 and forest.device == i.device
        assert forest.tolist() == _kruskal(ends.tolist(), n)
    if device == "cuda, always":
        # A chain with ascending edges is one long way for each of its points.
        chain = torch.arange(1024, dtype=torch.int32, device="cuda")
        assert boruvka._boruvka(chain[:-1], chain[1:], 1024) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_diagrams_do_not_depend_on_the_forest_path(monkeypatch):
    x = torch.rand(300, 3, generator=torch.Generator().manual_seed(4)).cuda()
    host = rips_persistence(x, 0.3, max_dim=2)
    monkeypatch.setattr(boruvka, "_EDGES", (0, 0))
    for a, b in zip(host, rips_persistence(x, 0.3, max_dim=2)):
        assert torch.equal(a, b)
