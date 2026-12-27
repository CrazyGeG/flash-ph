"""H0 and H1 from critical triangles, against definitions and giotto-ph."""
import math

import numpy as np
import pytest
import torch

from flash_ph import edges, rips_graph, rips_h1, rips_persistence, rips_prefix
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


def _graph(x, r):
    tiles, *_ = edges.near_tiles(x, r)

    def lengths(i, j):
        value = edges.pair_lengths(x, i, j, r)
        return value.masked_fill_(value < 0, math.inf)

    return rips_graph.build(tiles, len(x), lengths)


def _ends(f):
    return [tuple(sorted(ab)) for ab in f.edge[:len(f.length), :2].tolist()]


def _links(f):
    """For each edge: rank lookup, and the components of its link as vertex sets."""
    rank = {}
    for e, (i, j) in enumerate(_ends(f)):
        rank[i, j] = rank[j, i] = e
    out = []
    for e, (i, j) in enumerate(_ends(f)):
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
    faces = torch.full((len(f.length) + 1, 2), -7, dtype=torch.int32, device="cuda")
    return faces, rips_h1._critical_triangles(f, faces, 0, len(f.length))


def _check_links(f, faces, triangles, nearest=True):
    """Compare first and critical triangles with the components of all links."""
    rank, links = _links(f)
    ends = _ends(f)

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


@pytest.mark.parametrize("rows", [(64, 128, 256), (64,), (0,)])
@pytest.mark.parametrize("kind,n,r", CLOUDS + [("grid", 70, 2.), ("grid", 70, math.sqrt(5)),
                                               ("2", 200, .3)])
def test_neighbour_lists(monkeypatch, kind, n, r, rows):
    """Both orders of all lists, and the tables of the edges, against sorted edges."""
    # Longer lists than the widest kernel are sorted globally.
    monkeypatch.setattr(rips_graph, "_ROWS", rows)
    x = _cloud(kind, n, 7)
    f, g = rips_filtration(x, r), _graph(x, r)
    E = len(g.length)
    assert torch.equal(g.length, f.edge_dist)
    length = dict(zip(zip(f.edge_i.tolist(), f.edge_j.tolist()), f.edge_dist.tolist()))
    ends = _ends(g)
    assert dict(zip(ends, g.length.tolist())) == length
    # Marked pairs at the cutoff are no edges and follow all others.
    total = len(g.edge)
    assert sorted(g.order.tolist()) == list(range(total)) and total >= E
    assert torch.equal(g.order_size, g.edge[g.order.long(), 3])
    ptr = g.ptr.tolist()
    assert len(ptr) == n + 1 and ptr[-1] == 2 * total
    vertex, rank, near, near_rank = (
        v.tolist() for v in (g.vertex, g.rank, g.near, g.near_rank))
    pairs = [tuple(sorted(ab)) for ab in g.edge[:, :2].tolist()]
    for v in range(n):
        part = slice(ptr[v], ptr[v + 1])
        assert vertex[part] == sorted(vertex[part])
        assert near_rank[part] == sorted(near_rank[part])
        assert sorted(zip(vertex[part], rank[part])) == sorted(zip(near[part], near_rank[part]))
        assert all(pairs[e] == tuple(sorted((v, w))) for w, e in zip(vertex[part], rank[part]))
    for e, (a, b, start, size) in enumerate(g.edge.tolist()):
        earlier = [sum(k < e for k in near_rank[ptr[v]:ptr[v + 1]]) for v in (a, b)]
        assert start == ptr[a] and size == earlier[0] <= earlier[1]
    assert g.degree == max(np.diff(ptr))


@pytest.mark.parametrize("kind,n,r", CLOUDS)
def test_links_match_their_definition(monkeypatch, kind, n, r):
    monkeypatch.setattr(rips_h1, "_BIT_POINTS", 0)
    # The first guess for the output is too small, so the search runs twice.
    monkeypatch.setattr(rips_h1, "_CAPACITY", 1)
    f = _graph(_cloud(kind, n, 0), r)
    faces, triangles = _search(f)
    _check_links(f, faces, triangles)
    key = triangles[:, 0].long() * len(faces) + triangles[:, 1]
    assert (key.diff() > 0).all()


@pytest.mark.parametrize("held", [128, 5])
@pytest.mark.parametrize("kind,n,r", [c for c in CLOUDS if c[2] > 1] + [("torus", 70, 9.)])
def test_bit_rows_only_settle_connected_links(monkeypatch, kind, n, r, held):
    monkeypatch.setattr(rips_h1, "_BIT_EDGES", 1)
    monkeypatch.setattr(rips_h1, "_BIT_FIRST", 2)
    monkeypatch.setattr(rips_h1, "_BIT_GRAPHS", held)
    f = _graph(_cloud(kind, n, 1), r)
    E = len(f.length)
    faces = torch.empty((E + 1, 2), dtype=torch.int32, device="cuda")
    assert rips_h1._settle_connected(f, faces, 0, E)
    left = set((faces[:E, 0] == -2).nonzero()[:, 0].tolist())
    assert set(range(2 * n)) <= left and len(left) < E
    faces, triangles = _search(f)
    _check_links(f, faces, triangles, nearest=False)
    _, links = _links(f)
    assert all(len(links[e]) == 1 for e in range(E) if e not in left)


def _sources(x, r):
    matrix = rips_prefix.MatrixPrefixes(x, r, len(rips_filtration(x, r).edge_i))
    return rips_prefix.ListPrefixes(x, r, edges.near_tiles(x, r)[0]), matrix


@pytest.mark.parametrize("kind,n,r", CLOUDS)
def test_open_edges(monkeypatch, kind, n, r):
    monkeypatch.setattr(rips_prefix, "_LATE", n)
    x = _cloud(kind, n, 2)
    f = _graph(x, r)
    _, links = _links(f)
    ends, length = _ends(f), f.length.tolist()
    expected = [e for e, parts in enumerate(links) if not parts]
    for source in _sources(x, r):
        for limit in (0., length[expected[-1] // 2], length[expected[-1]]):
            pairs, found = source.open_from(limit)
            assert found.diff().ge(0).all()
            found = list(zip(map(tuple, pairs.sort(dim=1).values.tolist()), found.tolist()))
            exact = [(ends[e], length[e]) for e in expected if length[e] >= limit]
            assert sorted(found) == sorted(exact)


def test_search_for_open_edges_gives_up(monkeypatch):
    # Only one end of these edges is close to any third point.
    _, source = _sources(_cloud("2", 40, 0), 9.)
    for n in (600, 9000):
        half = torch.arange(n, device="cuda") < n // 2
        source.matrix = 1 + (half[:, None] == half).float()
        source.matrix.fill_diagonal_(math.inf)
        assert source.open_from(0.) is None
    # Lists are not searched if a sample shows many open edges.
    lists, _ = _sources(_cloud("2", 400, 0), .06)
    monkeypatch.setattr(rips_prefix, "_LATE", .01)
    assert lists.open_from(0.) is None
    monkeypatch.setattr(rips_prefix, "_LATE", 9.)
    assert lists.open_from(0.) is not None


def test_repeated_points_have_no_open_edges_at_other_copies(monkeypatch):
    monkeypatch.setattr(rips_prefix, "_LATE", 1)
    x = _cloud("2", 40, 0)
    expected = _sources(x, 9.)[1].open_from(1e-9)[1]
    assert len(expected) >= 39
    for source in _sources(x.repeat(20, 1), 9.):
        assert torch.equal(source.open_from(1e-9)[1], expected)


def test_quantiles_of_equal_lengths():
    # Lengths are 0, 1 and 3.
    x = torch.tensor([0., 1.] * 30 + [3.])[:, None].cuda()
    for source in _sources(x, 2.5):
        assert [source.quantile(k) for k in (0, 500, 10 ** 6)] == [1., 1., math.inf]
        assert source.quantile(source.edges - 1) == math.inf
        assert len(source.below(1.)[0].length) in (2 * 435, source.edges)
        assert source.below(1.)[1] == 2 * 435 and source.below(math.inf)[1] == source.edges
        assert [len(v) for v in source.open_from(99.)] == [0, 0]


@pytest.mark.parametrize("bits", [True, False])
@pytest.mark.parametrize("prefixes", [True, False])
@pytest.mark.parametrize("kind,n,r", [
    ("2", 1500, .12), ("3", 700, .5), ("5", 400, .7), ("20", 300, 1.6), ("2", 300, 9.),
    ("grid", 90, 9.), ("grid", 200, 1.8), ("circle", 300, 9.), ("circle", 300, 1.2),
    ("torus", 300, 9.), ("clusters", 200, 99.), ("clusters", 200, .5), ("1", 200, 9.),
])
def test_diagrams_match_giotto(monkeypatch, kind, n, r, bits, prefixes):
    if prefixes:
        monkeypatch.setattr(rips_prefix, "_MATRIX_EDGES", 1)
        monkeypatch.setattr(rips_prefix, "_MATRIX_SHARE", 0)
        monkeypatch.setattr(rips_prefix, "_FIRST", 3)
        monkeypatch.setattr(rips_h1, "_SAMPLE", 40)
        monkeypatch.setattr(edges, "ALL_TILES", 1)
    if bits:
        monkeypatch.setattr(rips_h1, "_BIT_EDGES", 1)
    else:
        monkeypatch.setattr(rips_h1, "_BIT_POINTS", 0)
    x = _cloud(kind, n, 3)
    for a, b in zip(rips_persistence(x, r), rips_persistence(x, r, backend="giotto")):
        assert torch.equal(a, b)


def _ends_of_prefixes(monkeypatch, matrix):
    """Force prefixes from a matrix or from lists, and record where they end."""
    monkeypatch.setattr(rips_prefix, "_MATRIX_EDGES", 20_000 if matrix else 1 << 40)
    monkeypatch.setattr(rips_prefix, "_LIST_EDGES", (20_000, 0))
    monkeypatch.setattr(rips_h1, "_SAMPLE", 100)
    ends = []
    search = rips_h1._critical_triangles
    monkeypatch.setattr(rips_h1, "_critical_triangles", lambda f, *a:
                        (f.n >= 600 and ends.append(a[-1])) or search(f, *a))
    return ends


@pytest.mark.parametrize("matrix", [True, False])
@pytest.mark.parametrize("kind,r,dies", [
    ("circle", 9., True), ("circle", 1.2, False), ("3", 9., True)])
def test_later_edges_are_skipped_once_no_class_is_left(monkeypatch, kind, r, dies, matrix):
    x = _cloud(kind, 600, 4)
    expected = rips_persistence(x, r, backend="giotto")
    ends = _ends_of_prefixes(monkeypatch, matrix)
    for a, b in zip(rips_persistence(x, r), expected):
        assert torch.equal(a, b)
    E = len(rips_filtration(x, r).edge_i)
    assert ends == sorted(set(ends)) and len(ends) == (1 if kind == "3" else 2)
    assert (ends[-1] < E) == dies == bool(expected[1][:, 1].isfinite().all())


@pytest.mark.parametrize("matrix", [True, False])
def test_open_edges_that_join_components_do_not_matter(monkeypatch, matrix):
    """Outliers and distant clusters are joined by some of the longest edges."""
    x = _cloud("3", 600, 4)
    far = torch.cat((x, x.new_tensor([[50., 0, 0], [0, 90, 0]]), x[:200] / 3 + 200))
    expected = rips_persistence(far, math.inf, backend="giotto")
    ends = _ends_of_prefixes(monkeypatch, matrix)
    for a, b in zip(rips_persistence(far, math.inf), expected):
        assert torch.equal(a, b)
    assert len(ends) == 1 and ends[0] < 802 * 801 // 2 // 4


@pytest.mark.parametrize("matrix", [True, False])
def test_late_classes_need_a_longer_prefix(monkeypatch, matrix):
    """Four clusters at the corners of a square: H1 starts between them."""
    x = _cloud("2", 600, 4) * .1
    x += 5. * torch.tensor([[0, 0], [0, 1], [1, 1], [1, 0]]).cuda().repeat(150, 1)
    expected = rips_persistence(x, math.inf, backend="giotto")
    assert expected[1][-1, 0] > 4 and expected[1][-1, 1] > 6
    _ends_of_prefixes(monkeypatch, matrix)
    for a, b in zip(rips_persistence(x, math.inf), expected):
        assert torch.equal(a, b)


def test_prefixes_always_grow(monkeypatch):
    """The sample estimates no edges up to the first limit, which would repeat it."""
    x = torch.zeros(400, 1)
    x[165] = 1
    x[[i for i in range(2, 400) if i != 165], 0] = torch.arange(3., 797., 2.)
    x = x.cuda()
    expected = rips_persistence(x, 9.)
    monkeypatch.setattr(rips_prefix, "_MATRIX_EDGES", 0)
    monkeypatch.setattr(rips_prefix, "_MATRIX_SHARE", 0)
    monkeypatch.setattr(rips_prefix, "_FIRST", 0)
    monkeypatch.setattr(rips_prefix, "_LATE", 4)
    for a, b in zip(rips_persistence(x, 9.), expected):
        assert torch.equal(a, b)

    class Stuck:
        edges = 100

        def count(self, length):
            return 0

        def quantile(self, count):
            return 1.

    assert rips_prefix.next_limit(Stuck(), 1., None, 0.) == math.inf


def test_a_sample_bounds_the_deaths_of_its_classes():
    a = torch.rand(3000, generator=torch.Generator().manual_seed(0)) * 2 * math.pi
    circle = torch.stack((a.cos(), a.sin()), 1).cuda()
    bound = rips_h1._last_death(circle, math.inf)
    last = float(rips_persistence(circle, math.inf)[1][:, 1].max())
    assert math.sqrt(3) - 1e-6 < last < bound < last + .1
    # The loop outlives a cutoff of 1. Small clouds are not worth a sample.
    assert rips_h1._last_death(circle, 1.) == math.inf
    assert rips_h1._last_death(circle[:100], math.inf) == math.inf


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
    assert rips_h1.rips_h0_h1(x, .8) is None
    for a, b in zip(expected, rips_persistence(x, .8)):
        assert torch.equal(a, b)


def test_too_many_critical_triangles_use_giotto(monkeypatch):
    x = _cloud("3", 150, 6)
    expected = rips_persistence(x, .8)
    monkeypatch.setattr(rips_h1, "_CAPACITY", 1)
    monkeypatch.setattr(rips_h1, "_MAX_TRIANGLES", 60)
    assert rips_h1.rips_h0_h1(x, .8) is None
    for a, b in zip(expected, rips_persistence(x, .8)):
        assert torch.equal(a, b)


def test_critical_triangles_are_counted_with_int64():
    f = _graph(_cloud("3", 150, 6), .8)
    E = len(f.length)
    faces, triangles = _search(f)
    count = torch.tensor([2 ** 31 + 7], device="cuda")
    out = torch.full((4, 3), -5, dtype=torch.int32, device="cuda")
    rips_h1.kernels.link_components[(E,)](
        torch.arange(E, dtype=torch.int32, device="cuda"), f.edge, f.near, f.near_rank,
        f.ptr, f.vertex, f.rank, faces, count, out, 4, f.degree.bit_length(), WIDTH=256)
    assert int(count) == 2 ** 31 + 7 + len(triangles) and (out == -5).all()


def test_graphs_without_triangles():
    square = torch.tensor([[0., 0.], [1., 0.], [1., 1.], [0., 1.], [9., 9.]], device="cuda")
    h0, h1 = rips_persistence(square, 1.2)
    assert h0[:, 1].tolist() == [1., 1., 1., math.inf, math.inf]
    assert h1.tolist() == [[1., math.inf]]
    assert [len(h) for h in rips_persistence(square, .5)] == [5, 0]
    # Float32 cannot rule out these pairs, but none is an edge.
    assert [len(h) for h in rips_persistence(square[:4], 1.)] == [4, 0]
    assert [len(h) for h in rips_persistence(square[:2], 1.2)] == [2, 0]
