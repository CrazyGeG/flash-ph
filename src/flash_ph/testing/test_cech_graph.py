"""Čech persistence from sorted neighbour lists, against definitions and the matrix."""
from fractions import Fraction
from itertools import combinations
import math

import numpy as np
import pytest
import torch

from flash_ph import cech, cech_graph, cech_late, cech_persistence, edges, rips_graph
from flash_ph.edges import pair_squares

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

INF = math.inf
KINDS = ["normal", "grid", "sphere", "scales", "torus", "near-grid", "clusters", "circle", "line"]


def _cloud(kind, n, d, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d))
    if kind == "grid":
        x = np.unique(rng.integers(-3, 4, (n, d)), axis=0).astype(float)
    elif kind == "sphere":
        x /= np.linalg.norm(x, axis=1, keepdims=True)
    elif kind == "scales":
        x *= np.where(rng.random((n, 1)) < .5, 1, 10. ** -rng.integers(1, 9, (n, 1)))
    elif kind == "torus":
        a = rng.random((n, 2)) * 2 * np.pi
        x = np.c_[np.cos(a), np.sin(a)] @ rng.normal(size=(4, max(d, 2)))
    elif kind == "near-grid":
        x = rng.integers(-2, 3, (n, d)) + 1e-6 * x
    elif kind == "clusters":
        x = .1 * x + 5 * rng.integers(0, 3, (n, d))
    elif kind == "circle":
        a = rng.random((n, 1)) * 2 * np.pi
        x = np.c_[np.cos(a), np.sin(a)] + .05 * rng.normal(size=(n, 2))
    elif kind == "line":
        x = x[:, :1] * rng.normal(size=(1, d))
    return torch.from_numpy(x.astype(np.float32)).cuda()


def _radius(x, share):
    if share == 1:
        return INF
    return float(torch.pdist(x.double()).quantile(share)) / 2


def _without_graph(monkeypatch, x, r):
    with monkeypatch.context() as m:
        m.setattr(cech_graph, "_MAX_EDGES", 0)
        return cech_persistence(x, r)


def _start_with(monkeypatch, share):
    """Begin with a graph of this share of the pairs, whatever classes that leaves."""
    def first(late):
        lengths = cech_graph._Lengths(late.points, late.cutoff)
        limit = lengths.quantile(share * lengths.every)
        found = None
        if 0 < limit < late.cutoff:
            graph = cech_graph._graph(late.points, limit)
            found = graph and late.open_pairs(graph, limit)
        if not found:
            none = torch.empty((0, 2), dtype=torch.int32, device=late.points.device)
            return late.cutoff, none, none.new_empty(0, dtype=torch.float64), lengths
        pairs, square = found
        keep = late.inner_points(pairs, stop=True) < 0
        return limit, pairs[keep], square[keep], lengths
    monkeypatch.setattr(cech_graph, "_first_limit", first)


@pytest.mark.parametrize("search", [
    "default", "small graphs", "scan", "no table", "no coordinates", "scales"])
@pytest.mark.parametrize("kind", KINDS)
def test_matches_the_matrix(monkeypatch, kind, search):
    if search == "small graphs":
        monkeypatch.setattr(cech_graph, "_OWNERS", 0)
        monkeypatch.setattr(cech_graph, "_SAMPLE", 30)
    elif search == "scan":
        monkeypatch.setattr(cech_graph, "_OWNER_COST", 0)
    elif search == "no table":
        monkeypatch.setattr(rips_graph, "_TABLE_BLOCKS", 0)
    elif search == "no coordinates":
        monkeypatch.setattr(cech_graph, "MAX_AXES", 0)
    elif search == "scales":
        monkeypatch.setattr(cech_graph, "_BAND", .3)
    for seed in range(8):
        rng = np.random.default_rng(100 + seed)
        x = _cloud(kind, int(rng.integers(20, 300)), int(rng.integers(1, 9)), seed)
        r = _radius(x, [1, .02, .2, .6][seed % 4])
        if search in ("small graphs", "scan"):
            _start_with(monkeypatch, [.05, .2, .5, .8, .01][seed % 5])
        found = cech_graph.graph_diagrams(x.unique(dim=0), 4 * r * r)
        assert found is not None
        for a, b in zip(cech_persistence(x, r), _without_graph(monkeypatch, x, r)):
            assert torch.equal(a, b)


def _squares(graph):
    """Squared lengths of the edges by their ends, and the ends by rank."""
    ends = [tuple(ab) for ab in graph.ends(slice(len(graph.length))).tolist()]
    square = {}
    for (i, j), v in zip(ends, graph.length.tolist()):
        square[i, j] = square[j, i] = v
    return square, ends


def _ball(square, *points):
    """Exact, since tiny differences between these values matter."""
    a, b, c = sorted(Fraction(square[e]) for e in combinations(points, 2))
    return c if a + b <= c else 4 * a * b * c / (2 * (a * b + b * c + a * c) - a*a - b*b - c*c)


def _float_ball(a, b, c):
    a, b, c = np.sort(np.stack(np.broadcast_arrays(a, b, c)), axis=0)
    with np.errstate(all="ignore"):
        acute = 4 * a * b * c / (2 * (a * b + b * c + a * c) - a * a - b * b - c * c)
    return np.where(a + b <= c, c, acute)


def _check_left_out(count, square, listed, limit):
    """Any other triangle is obtuse, too large, or the sum of three smaller ones."""
    D = np.full((count, count), INF)
    for e, v in square.items():
        D[e] = v
    for points in combinations(range(count), 3):
        sides = sorted(square.get(e, INF) for e in combinations(points, 2))
        if points in listed or sides[2] == INF or (
                Fraction(sides[0]) + Fraction(sides[1]) <= sides[2]):
            continue
        value = _ball(square, *points)
        if value >= limit * (1 - 1e-9):
            continue
        p, q, r = points
        largest = np.maximum.reduce([
            _float_ball(D[p, q], D[p], D[q]), _float_ball(D[p, r], D[p], D[r]),
            _float_ball(D[q, r], D[q], D[r])])
        if np.nanmin(largest) < float(value) * (1 - 1e-9):
            continue
        # Too close for float64.
        assert any(
            all(e in square for e in combinations((*points, c), 2) if c in e)
            and all(_ball(square, a, b, c) < value for a, b in combinations(points, 2))
            for c in range(count) if c not in points)


@pytest.mark.parametrize("axes", [0, 64])
@pytest.mark.parametrize("kind, share", [
    ("normal", 1), ("normal", .3), ("grid", 1), ("grid", .4), ("sphere", 1), ("near-grid", 1),
    ("scales", 1), ("torus", .2), ("line", 1)])
def test_edges_and_triangles_match_their_definition(monkeypatch, kind, share, axes):
    monkeypatch.setattr(cech_graph, "MAX_AXES", axes)
    for d in (2, 3, 6):
        x = _cloud(kind, 40, d, d).unique(dim=0)
        limit = 4 * _radius(x, share) ** 2
        graph = cech_graph._graph(x, limit)
        faces, triangles, ball = cech_graph._needed(graph, limit, len(graph.length))
        square, ends = _squares(graph)
        rank = {ab: e for e, ab in enumerate(ends)}
        n = range(len(x))
        for e, (p, q) in enumerate(ends):
            inside = [m for m in n if (p, m) in square and (q, m) in square
                      and square[p, m] + square[q, m] < square[p, q] * (1 - cech._MARGIN)]
            u, v = faces[e].tolist()
            if inside:
                # Both edges to one inner point are shorter.
                m, = set(ends[u]) & set(ends[v])
                assert m in inside and {u, v} == {
                    rank[min(a, m), max(a, m)] for a in (p, q)} and max(u, v) < e
            else:
                assert u == v == -1
        listed = set()
        for (a, b, c), value in zip(triangles.tolist(), ball.tolist()):
            points = tuple(sorted(set(ends[a]) | set(ends[b]) | set(ends[c])))
            assert len(points) == 3 and a > max(b, c)
            assert value == pytest.approx(float(_ball(square, *points)), rel=1e-9)
            assert value < limit
            listed.add(points)
        assert len(listed) == len(triangles) and (ball.diff() >= 0).all()
        _check_left_out(len(x), square, listed, limit)


def _limits(monkeypatch):
    """Record the squared limits and sizes of all graphs."""
    graphs, build = [], cech_graph._graph

    def spy(points, limit):
        graph = build(points, limit)
        graphs.append((len(points), limit, graph and len(graph.length)))
        return graph
    monkeypatch.setattr(cech_graph, "_graph", spy)
    return graphs


@pytest.mark.parametrize("kind, d", [("sphere", 3), ("normal", 2), ("torus", 8)])
def test_later_pairs_are_skipped_once_no_class_is_left(monkeypatch, kind, d):
    x = _cloud(kind, 1500, d, 0)
    expected = _without_graph(monkeypatch, x, INF)
    graphs = _limits(monkeypatch)
    monkeypatch.setattr(cech_graph, "_TRIAL", 1)
    for a, b in zip(cech_persistence(x), expected):
        assert torch.equal(a, b)
    assert graphs[-1][1] < INF and graphs[-1][2] < 1500 * 1499 // 4


def test_distant_points_do_not_need_all_pairs(monkeypatch):
    """Outliers and distant clusters are joined by some of the longest critical edges."""
    x = _cloud("sphere", 1000, 3, 1)
    far = torch.cat((x, x.new_tensor([[50., 0, 0]]), x[:300] / 3 - 200))
    expected = _without_graph(monkeypatch, far, INF)
    graphs = _limits(monkeypatch)
    monkeypatch.setattr(cech_graph, "_TRIAL", 1)
    monkeypatch.setattr(cech_graph, "_OWNER_COST", 1)
    for a, b in zip(cech_persistence(far), expected):
        assert torch.equal(a, b)
    assert graphs[-1][1] < 1
    # Together, three distant parts start a class.
    far[1000] = far.new_tensor([-300, 100, 0])
    expected = _without_graph(monkeypatch, far, INF)
    assert expected[1][-1, 0] > 180
    for a, b in zip(cech_persistence(far), expected):
        assert torch.equal(a, b)


def test_loops_that_die_late(monkeypatch):
    """A long loop without outliers."""
    x = _cloud("circle", 800, 2, 2)
    monkeypatch.setattr(cech_graph, "_SAMPLE", 100)
    for r in (INF, .7):
        expected = _without_graph(monkeypatch, x, r)
        birth, death = expected[1][expected[1].diff(dim=1).argmax()].tolist()
        assert death > 3 * birth
        for owners in (1 << 22, 0):
            with monkeypatch.context() as m:
                graphs = _limits(m)
                m.setattr(cech_graph, "_TRIAL", 1)
                m.setattr(cech_graph, "_OWNERS", owners)
                for a, b in zip(cech_persistence(x, r), expected):
                    assert torch.equal(a, b)
            if r == .7:
                # The loop lives on, and there is nothing more to search.
                assert graphs[-1][1] < 1
                continue
            # Without the scan for late triangles, a sample tells how long the loop lives.
            assert any(n == 100 for n, _, _ in graphs) == (owners == 0)
            assert (graphs[-1][1] > 3.99 * death ** 2) == (owners == 0)


def test_four_clusters_start_a_class_late(monkeypatch):
    x = _cloud("normal", 800, 2, 3) * .05
    x += 5. * torch.tensor([[0, 0], [0, 1], [1, 1], [1, 0]]).cuda().repeat(200, 1)
    expected = _without_graph(monkeypatch, x, INF)
    assert expected[1][-1, 0] > 2 and expected[1][-1, 1] > 3
    monkeypatch.setattr(cech_graph, "_TRIAL", 1)
    for cost in (0, 1 << 32):
        monkeypatch.setattr(cech_graph, "_OWNER_COST", cost)
        for a, b in zip(cech_persistence(x), expected):
            assert torch.equal(a, b)


@pytest.mark.parametrize("name, value", [
    ("_OPEN_BLOCKS", 3), ("_DOUBTFUL", 3), ("_OWNERS", 0), ("_MAX_EDGES", 30_000),
    ("_WIDTHS", (32, 64))])
def test_limits_are_respected(monkeypatch, name, value):
    x = _cloud("normal", 600, 3, 4)
    expected = _without_graph(monkeypatch, x, INF)
    monkeypatch.setattr(cech_graph, "_TRIAL", 1)
    module = cech_graph if hasattr(cech_graph, name) else cech_late
    monkeypatch.setattr(module, name, value)
    if name == "_MAX_EDGES":
        # Late triangles are found without a graph of all pairs, unless that is too slow.
        assert cech_graph.graph_diagrams(x, INF) is not None
        monkeypatch.setattr(cech_graph, "_OWNERS", 0)
    if name in ("_MAX_EDGES", "_WIDTHS"):
        assert cech_graph.graph_diagrams(x, INF) is None
    for a, b in zip(cech_persistence(x), expected):
        assert torch.equal(a, b)


def test_more_triangles_than_expected(monkeypatch):
    """The first guess for the output is too small, so the search runs twice."""
    x = _cloud("normal", 500, 12, 5)
    launches = []
    kernel = cech_graph.kernels.lens

    class Spy:
        def __getitem__(self, grid):
            launches.append(grid)
            return kernel[grid]
    monkeypatch.setattr(cech_graph.kernels, "lens", Spy())
    expected = cech_persistence(x)
    once = len(launches)
    monkeypatch.setattr(cech_graph, "max", lambda *a: 1000 if a[0] == 1 << 16 else max(*a),
                        raising=False)
    for a, b in zip(cech_persistence(x), expected):
        assert torch.equal(a, b)
    assert len(launches) == 3 * once


def test_many_equal_lengths(monkeypatch):
    """Each point has 56 nearest neighbours, so no graph can have 24 edges per point."""
    x = torch.zeros(435, 30).cuda()
    x[torch.arange(435)[:, None], torch.combinations(torch.arange(30))] = 1
    expected = _without_graph(monkeypatch, x, INF)
    graphs = _limits(monkeypatch)
    monkeypatch.setattr(cech_graph, "_TRIAL", 1)
    for a, b in zip(cech_persistence(x), expected):
        assert torch.equal(a, b)
    assert graphs[0] == (435, pytest.approx(2), 435 * 28)


def test_edges_of_very_different_length():
    """For the edge from 0 to 2**-40, the point at 2**100 overflows in float32."""
    x = torch.tensor([0, 2 ** -41, 2 ** -40, 1, 2. ** 100])[:, None].cuda()
    h0, h1 = cech_persistence(x)
    assert h0[:, 1].tolist() == [2 ** -42, 2 ** -42, .5, 2. ** 99, INF] and not len(h1)
    for n in range(6, 40, 3):
        y = torch.cat((x, 2. ** 100 * (1 + torch.arange(1, n - 4.).cuda()[:, None] / 64)))
        graph = cech_graph._graph(y, INF)
        faces = cech_graph._needed(graph, INF, len(graph.length))[0]
        assert (faces.amax(1) < torch.arange(len(faces)).cuda()).all()


def test_very_distant_point(monkeypatch):
    """Squares of its coordinates overflow in float32."""
    a = torch.arange(1534.).cuda() / 4096
    x = torch.cat((a, a.new_tensor([1, 2. ** 80])))[:, None]
    found = cech_persistence(x, 1.)
    assert found[0][:, 1].isinf().sum() == 2 and found[0][-3, 1] == (1 - 1533 / 4096) / 2
    for a, b in zip(found, _without_graph(monkeypatch, x, 1.)):
        assert torch.equal(a, b)


@pytest.mark.parametrize("power", [20, 40, 60])
def test_nearly_equal_points_beyond_the_first_graph(monkeypatch, power):
    """Two edges of a triangle tie, and the third one is too short to matter."""
    a = torch.arange(1534.).cuda() / 4096
    eps = 2. ** -power
    x = torch.cat((torch.stack((a - 5, 0 * a - 5), 1),
                   a.new_tensor([[-eps, 2 * eps], [0, 0], [0, 1]])))
    found = cech_persistence(x, 1.)
    assert not len(found[1])
    for a, b in zip(found, _without_graph(monkeypatch, x, 1.)):
        assert torch.equal(a, b)


def test_limit_does_not_pass_the_cutoff(monkeypatch):
    """The quantile that gives the limit is just below the cutoff."""
    n = 28
    x = torch.zeros(3 * n + 3, 7).cuda()
    for k in range(3):
        x[k * n:(k + 1) * n, 2 * k:2 * k + 2] = .5
        x[k * n:(k + 1) * n, 6] = torch.arange(n).cuda() * (2 ** -22 / n)
    x[-3, :6] = 1 / 8
    x[-2:, 0] = -4
    x[-1, 1] = 1
    x[-1, 6] = 2 ** -20
    r = .5 * (1 + 2 ** -43)
    graphs = _limits(monkeypatch)
    monkeypatch.setattr(cech_graph, "_TRIAL", 1)
    monkeypatch.setattr(cech_graph, "_FIRST", 1)
    found = cech_persistence(x, r)
    assert all(limit <= 4 * r * r for _, limit, _ in graphs)
    assert found[0][:, 1].isinf().sum() == 3
    for a, b in zip(found, _without_graph(monkeypatch, x, r)):
        assert torch.equal(a, b)


def test_triangle_just_below_the_cutoff(monkeypatch):
    """With 64 coordinates, a float32 sum of squares is off by more than the gap."""
    x = torch.zeros(4, 64).cuda()
    x[1, 0] = 2
    x[1, 2:] = 2 ** -11 * (1 + 2 ** -15)
    x[2:] = x[1] / 2
    x[2, 1] = 1.001
    x[3, 1] = -.99975
    r = 1.0000027
    late = cech_late.Late(x[edges.spatial_order(x)], 4 * r * r)
    graph = cech_graph._graph(late.points, 2.2)
    pairs, square = late.open_pairs(graph, 2.2 * .75, owner=True)
    corners, ball = late.triangles(pairs)
    assert square[-1] == pair_squares(x, *x.new_tensor([[0], [1]]).int()) and len(ball) == 1
    assert ball < late.cutoff


def test_inner_point_that_only_counts_in_the_last_digit():
    """Two points give sums on both sides of the bound, one rounding apart."""
    x = torch.tensor([
        [-1, 2.e-10, 0, 0], [1, 2.e-10, 0, 0],
        [0, .9999992251396179, .0012449531350284815, 3.4431034237059066e-06],
        [0, .9999985098838806, .001726385555230081, 4.788770638697315e-06]]).cuda()
    pair = torch.tensor([[0, 1]], dtype=torch.int32, device="cuda")
    s = torch.tensor([2, 3], dtype=torch.int32, device="cuda")
    total = sum(pair_squares(x, end.repeat(2), s) for end in pair.T.contiguous())
    bound = pair_squares(x, *pair.T) * (1 - cech._MARGIN)
    assert (total < bound).tolist() == [False, True]
    for stop in (False, True):
        assert cech_late.Late(x, INF).inner_points(pair, stop).tolist() == [3]


def test_no_edges():
    x = torch.arange(3000.)[:, None].cuda()
    for r in (.2, .5):
        h0, h1 = cech_persistence(x, r)
        assert h0[:, 1].isinf().all() and not len(h1)
    h0, h1 = cech_persistence(x, .50001)
    assert h0[:, 1].tolist() == [.5] * 2999 + [INF] and not len(h1)


def test_ranks_of_pairs():
    x = _cloud("normal", 900, 3, 6)
    graph = cech_graph._graph(x, float(torch.pdist(x[:400]).quantile(.2)) ** 2)
    i, j = torch.randint(len(x), (2, 5000), device=x.device, dtype=torch.int32)
    i, j = i[i != j], j[i != j]
    for table in (True, False):
        rank = torch.empty_like(i)
        cech_graph.kernels.pair_ranks[(40,)](
            i, j, rank, *graph.lookup(), len(i), len(graph.length), BLOCK=128, LOOKUP=table)
        hit = rank >= 0
        assert torch.equal(hit, pair_squares(x, i, j) < graph.length[-1] * (1 + 1e-15))
        assert torch.equal(graph.ends(rank[hit].long()),
                           torch.stack((torch.minimum(i, j), torch.maximum(i, j)), 1)[hit])


@pytest.mark.parametrize("kind, d", [
    ("normal", 4), ("near-grid", 3), ("grid", 3), ("clusters", 2), ("circle", 2)])
def test_inner_points_of_pairs(monkeypatch, kind, d):
    monkeypatch.setattr(cech_late, "_SIZE", 32)
    x = _cloud(kind, 700, d, 7).unique(dim=0)
    x = x[edges.spatial_order(x)]
    late = cech_late.Late(x, INF)
    pairs = torch.combinations(torch.arange(len(x), device=x.device)).int()[::5]
    i, j = pairs.T.contiguous()
    own = pair_squares(x, i, j)
    # The sums that decide, for all points.
    rows = [pair_squares(x, i, torch.full_like(i, s)) + pair_squares(x, j, torch.full_like(j, s))
            for s in range(len(x))]
    total = torch.stack(rows, 1).scatter(1, pairs.long(), INF)
    inside = total < own[:, None] * (1 - cech._MARGIN)
    assert .01 < inside.any(1).double().mean() < 1
    for stop in (False, True):
        m = late.inner_points(pairs, stop).long()
        assert torch.equal(m >= 0, inside.any(1))
        found = m >= 0
        assert inside[found, m[found]].all()
        if not stop:
            chosen = total[found, m[found]]
            assert torch.allclose(chosen, total[found].amin(1), rtol=1e-5)


def test_inner_point_with_very_small_coordinates():
    """Scaling rounds one coordinate to zero, which a chain of roundings carries up."""
    columns = [(2. ** -98, 2. ** -98, -2. ** -150, 0)]
    for j in (-98, -72, -46):
        h = 2. ** j
        columns += [(h / 2, h / 2, 0, 0), (h / 2, h / 2, h * 2 ** -51, h * 2 ** -51),
                    (h * 2 ** 26, h * 2 ** 26, 0, 0)]
    a = 2. ** -20
    r = a * (1 + 2 ** -12)
    columns.append((-r, r, 0, 0))
    unit = a * a * 2 ** -52
    gap = int((2 * r * r * (1 - 1e-10) - 2 * unit - a * a - r * r) / unit)
    for bit in range(1, gap.bit_length()):
        if gap >> bit & 1:
            h = a * 2 ** (bit // 2 - 26)
            columns += [(0, 0, -h, h)] * (2 if bit % 2 else 1)
    columns.append((.75, .75, .75, .75))
    x = torch.from_numpy((np.array(columns).T * 2. ** 81).astype(np.float32)).cuda()
    pair = torch.tensor([[0, 1]], dtype=torch.int32, device="cuda")
    s = torch.tensor([2, 3], dtype=torch.int32, device="cuda")
    total = sum(pair_squares(x, end.repeat(2), s) for end in pair.T.contiguous())
    bound = pair_squares(x, *pair.T) * (1 - cech._MARGIN)
    assert (total < bound).tolist() == [False, True]
    for stop in (False, True):
        assert cech_late.Late(x, INF).inner_points(pair, stop).tolist() == [3]


@pytest.mark.parametrize("kind", ["normal", "grid", "sphere", "near-grid", "clusters", "circle"])
def test_late_triangles_match_their_definition(monkeypatch, kind):
    monkeypatch.setattr(cech_late, "_SIZE", 16)
    for seed in range(3):
        x = _cloud(kind, 45, 2 + seed, seed).unique(dim=0)
        cutoff = 4 * _radius(x, [1, .5, .8][seed]) ** 2
        late = cech_late.Late(x, cutoff)
        pairs = torch.combinations(torch.arange(len(x), device=x.device)).int()
        pairs = pairs[pair_squares(x, *pairs.T) < cutoff]
        corners, ball = late.triangles(pairs)
        square = {}
        for (i, j), v in zip(pairs.tolist(), pair_squares(x, *pairs.T).tolist()):
            square[i, j] = square[j, i] = v
        listed = {tuple(sorted(c)) for c in corners.tolist()}
        assert len(listed) == len(corners) and (ball.diff() >= 0).all()
        for c, value in zip(corners.tolist(), ball.tolist()):
            assert value == pytest.approx(float(_ball(square, *c)), rel=1e-9) and value < cutoff
            assert square[c[0], c[1]] >= max(square[c[0], c[2]], square[c[1], c[2]])
        _check_left_out(len(x), square, listed, cutoff)
