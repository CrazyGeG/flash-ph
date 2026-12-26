"""H0 and H1 from critical triangles, against definitions and giotto-ph."""
import math

import numpy as np
import pytest
import torch

from flash_ph import rips_h1, rips_persistence
from flash_ph.rips import rips_filtration

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _cloud(kind, n, seed):
    rng = np.random.default_rng(seed)
    if kind == "grid":  # many edges of equal length, and repeated points
        x = rng.integers(0, 4, (n, 3))
    elif kind == "circle":
        a = rng.random(n) * 2 * np.pi
        x = np.c_[np.cos(a), np.sin(a)] + .05 * rng.normal(size=(n, 2))
    elif kind == "torus":
        a = rng.random((n, 2)) * 2 * np.pi
        x = np.c_[np.cos(a), np.sin(a)]
    elif kind == "clusters":  # far apart, one of them a single location
        x = rng.random((n, 2)) + 9 * (np.arange(n) % 3)[:, None]
        x[::3] = 0
    else:
        x = rng.random((n, int(kind)))
    return torch.from_numpy(x.astype(np.float32)).cuda()


def _links(f):
    """For each edge: rank lookup, and the components of its link as vertex sets."""
    rank = {}
    for e, (i, j) in enumerate(zip(f.edge_i.tolist(), f.edge_j.tolist())):
        rank[i, j] = rank[j, i] = e
    out = []
    for e, (i, j) in enumerate(zip(f.edge_i.tolist(), f.edge_j.tolist())):
        left = {x for x in range(f.n)
                if rank.get((i, x), e) < e and rank.get((j, x), e) < e}
        parts = []
        while left:
            part, front = set(), {min(left)}
            while front:
                part |= front
                front = {y for y in left - part for x in front if rank.get((x, y), e) < e}
            parts.append(part)
            left -= part
        out.append(parts)
    return rank, out


CLOUDS = [("2", 45, .5), ("3", 40, 9.), ("6", 40, .9), ("grid", 40, 9.), ("circle", 40, 9.),
          ("clusters", 40, 99.)]


def _search(f):
    faces = torch.full((len(f.edge_i) + 1, 2), -7, dtype=torch.int32, device="cuda")
    near = rips_h1._near_lists(f)
    return near, faces, rips_h1._critical_triangles(f, near, faces, 0, len(f.edge_i))


def _check_links(f, faces, triangles, nearest=True):
    """Compare first and critical triangles with the components of all links."""
    rank, links = _links(f)
    ends = list(zip(f.edge_i.tolist(), f.edge_j.tolist()))

    def vertex(e, faces):
        """Third vertex of the triangle on edge e with two other edges."""
        x, = set(ends[faces[0]]) & set(ends[faces[1]])
        assert {rank[ends[e][0], x], rank[ends[e][1], x]} == set(faces)
        return x

    critical = {}
    for e, *others in triangles.tolist():
        critical.setdefault(e, []).append(vertex(e, others))
    for e, parts in enumerate(links):
        if not parts:
            assert faces[e].tolist() == [-1, -1] and e not in critical
            continue
        x = vertex(e, faces[e].tolist())
        i, j = ends[e]
        if nearest:
            assert x == min(set().union(*parts), key=lambda y: max(rank[i, y], rank[j, y]))
        # The first triangle and the critical ones hit each component once.
        found = [x] + critical.get(e, [])
        assert len(found) == len(parts)
        assert all(sum(y in part for y in found) == 1 for part in parts)


@pytest.mark.parametrize("kind,n,r", CLOUDS)
def test_links_match_their_definition(monkeypatch, kind, n, r):
    monkeypatch.setattr(rips_h1, "_BIT_POINTS", 0)
    # The first guess for the output is too small, so the search runs twice.
    monkeypatch.setattr(rips_h1, "_CAPACITY", 1)
    f = rips_filtration(_cloud(kind, n, 0), r)
    _, faces, triangles = _search(f)
    _check_links(f, faces, triangles)
    key = triangles[:, 0].long() * len(faces) + triangles[:, 1]
    assert (key.diff() > 0).all()


@pytest.mark.parametrize("held", [128, 5])
@pytest.mark.parametrize("kind,n,r", [c for c in CLOUDS if c[2] > 1] + [("torus", 70, 9.)])
def test_bit_rows_only_settle_connected_links(monkeypatch, kind, n, r, held):
    monkeypatch.setattr(rips_h1, "_BIT_EDGES", 1)
    monkeypatch.setattr(rips_h1, "_BIT_FIRST", 2)
    monkeypatch.setattr(rips_h1, "_BIT_GRAPHS", held)
    f = rips_filtration(_cloud(kind, n, 1), r)
    E = len(f.edge_i)
    left = []
    settle = rips_h1._settle_connected
    monkeypatch.setattr(rips_h1, "_settle_connected",
                        lambda *a: left.append(settle(*a)) or left[-1])
    _, faces, triangles = _search(f)
    left = set(left[0].tolist())
    assert set(range(2 * n)) <= left and len(left) < E
    _check_links(f, faces, triangles, nearest=False)
    _, links = _links(f)
    assert all(len(links[e]) == 1 for e in range(E) if e not in left)


@pytest.mark.parametrize("kind,n,r", CLOUDS)
def test_last_open_edge(kind, n, r):
    f = rips_filtration(_cloud(kind, n, 2), r)
    _, links = _links(f)
    expected = max(e for e, parts in enumerate(links) if not parts)
    assert rips_h1._last_open_edge(f, rips_h1._near_lists(f)) == expected


@pytest.mark.parametrize("bits", [True, False])
@pytest.mark.parametrize("kind,n,r", [
    ("2", 1500, .12), ("3", 700, .5), ("5", 400, .7), ("20", 300, 1.6), ("2", 300, 9.),
    ("grid", 90, 9.), ("grid", 200, 1.8), ("circle", 300, 9.), ("circle", 300, 1.2),
    ("torus", 300, 9.), ("clusters", 200, 99.), ("clusters", 200, .5), ("1", 200, 9.),
])
def test_diagrams_match_giotto(monkeypatch, kind, n, r, bits):
    if bits:
        monkeypatch.setattr(rips_h1, "_BIT_EDGES", 1)
    else:
        monkeypatch.setattr(rips_h1, "_BIT_POINTS", 0)
    x = _cloud(kind, n, 3)
    for a, b in zip(rips_persistence(x, r), rips_persistence(x, r, backend="giotto")):
        assert torch.equal(a, b)


@pytest.mark.parametrize("kind,r,dies", [("circle", 9., True), ("circle", 1.2, False),
                                         ("3", 9., True)])
def test_later_edges_are_skipped_once_no_class_is_left(monkeypatch, kind, r, dies):
    x = _cloud(kind, 250, 4)
    expected = rips_persistence(x, r, backend="giotto")[1]
    monkeypatch.setattr(rips_h1, "_STAGE", 2000)
    ends = []
    search = rips_h1._critical_triangles
    monkeypatch.setattr(rips_h1, "_critical_triangles",
                        lambda *a: ends.append(a[-1]) or search(*a))
    assert torch.equal(rips_persistence(x, r)[1], expected)
    E = len(rips_filtration(x, r).edge_i)
    assert ends == sorted(ends) and len(ends) > 1 - dies
    assert (ends[-1] < E) == dies == bool(expected[:, 1].isfinite().all())


def test_large_boundaries_are_computed_in_parts(monkeypatch):
    x = _cloud("5", 300, 5)
    expected = rips_persistence(x, .9)[1]
    parts = []
    flow = rips_h1._flow
    monkeypatch.setattr(rips_h1, "_MAX_ENTRIES", 2000)
    monkeypatch.setattr(rips_h1, "_flow", lambda *a: parts.append(len(a[1])) or flow(*a))
    assert torch.equal(rips_persistence(x, .9)[1], expected)
    assert len(parts) > 3 and min(parts) < max(parts)


def test_links_beyond_the_search_width_use_giotto(monkeypatch):
    x = _cloud("3", 150, 6)
    expected = rips_persistence(x, .8)
    monkeypatch.setattr(rips_h1, "_WIDTHS", (32,))
    assert rips_h1.rips_h0_h1(rips_filtration(x, .8)) is None
    for a, b in zip(expected, rips_persistence(x, .8)):
        assert torch.equal(a, b)


def test_graphs_without_triangles():
    square = torch.tensor([[0., 0.], [1., 0.], [1., 1.], [0., 1.], [9., 9.]], device="cuda")
    h0, h1 = rips_persistence(square, 1.2)
    assert h0[:, 1].tolist() == [1., 1., 1., math.inf, math.inf]
    assert h1.tolist() == [[1., math.inf]]
    assert [len(h) for h in rips_persistence(square, .5)] == [5, 0]
    assert [len(h) for h in rips_persistence(square[:2], 1.2)] == [2, 0]
