"""Slow references for the tests, which share no code with the package."""
from fractions import Fraction
from itertools import combinations
import math

import numpy as np
import torch

INF = math.inf


def cloud(kind: str, n: int, d: int, seed: int) -> torch.Tensor:
    """Random points on CUDA."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d))
    if kind == "uniform":
        x = rng.random((n, d))
    elif kind == "grid":  # many equal lengths, repeated points and right angles
        x = rng.integers(-2, 3, (n, d))
    elif kind == "near-grid":
        x = rng.integers(-2, 3, (n, d)) + 1e-6 * x
    elif kind == "sphere":
        x /= np.linalg.norm(x, axis=1, keepdims=True)
    elif kind == "scales":  # lengths from 1 down to 1e-8
        x *= 10.0 ** -rng.integers(0, 9, (n, 1))
    elif kind == "clusters":  # far apart, one of them a single location
        x = .1 * x + 5 * (np.arange(n) % 4)[:, None]
        x[::4] = 0
    elif kind == "torus":
        a = rng.random((n, 2)) * 2 * np.pi
        x = np.c_[np.cos(a), np.sin(a)] @ rng.normal(size=(4, max(d, 2)))
    elif kind == "circle":
        a = rng.random(n) * 2 * np.pi
        x = np.c_[np.cos(a), np.sin(a)] + .05 * rng.normal(size=(n, 2))
    elif kind == "round":  # all acute triangles have nearly the same ball
        a = (np.arange(n) / n if seed % 2 else rng.random(n)) * 2 * np.pi
        x = np.c_[np.cos(a), np.sin(a)] @ np.linalg.qr(rng.normal(size=(max(d, 2), 2)))[0].T
    elif kind == "line":
        x = x[:, :1] * rng.normal(size=(1, d))
    return torch.from_numpy(x.astype(np.float32)).cuda()


CLOUDS = ["normal", "uniform", "grid", "near-grid", "sphere", "scales", "clusters", "torus",
          "circle", "round", "line"]


def _below(kind, square, r):
    """Whether edges of these squared lengths have a radius below r, as documented."""
    # Repeated points meet at any positive radius, even if its square is zero.
    below = np.sqrt(square) < 2 * r if kind == "rips" else square < 4 * r * r
    return below | (square == 0) & (r > 0)


def _tetrahedron(square, last):
    """Squared diameter, from six squared sides and the largest face value.

    A proper support lies on a face. Otherwise solve twice the Gram matrix
    at the first corner against its three squared distances to the others.
    """
    # The numerator has degree four in squares. Keep it in range
    # even for points near either end of the float32 exponent range.
    scale = 1
    if not isinstance(last, Fraction) and last and not 2.0 ** -220 < last < 2.0 ** 220:
        scale = 2.0 ** math.frexp(last)[1]
        square = [s / scale for s in square]
    a, b, c, d, e, f = square
    x, y, z = a + b - d, a + c - e, b + c - f
    u, v, w = 4 * b * c - z * z, 4 * a * c - y * y, 4 * a * b - x * x
    h, i, j = y * z - 2 * c * x, x * z - 2 * b * y, x * y - 2 * a * z
    det = 2 * a * u + x * h + y * i
    p, q, s = a * u + b * h + c * i, a * h + b * v + c * j, a * i + b * j + c * w
    # The ball of a flat one is that of a face, but rounding could hide this.
    flat = not isinstance(last, Fraction) and det <= 2.0 ** -40 * 8 * a * b * c
    if flat or min(p, q, s, det - p - q - s) <= 0:
        return last
    return max(last, scale * (2 * (a * p + b * q + c * s) / det))


def _balls(a, b, c):
    """Squared diameters of the smallest balls around triangles, rounded once."""
    # More digits than float64 has decide most of them, and rational numbers the others.
    x, y, z = (v.astype(np.longdouble) for v in (a, b, c))
    t = (y - z) + x
    with np.errstate(all="ignore"):
        value = np.where(t > 0, z + z * t * t / (4 * x * y - t * t), z)
    low, high = (np.fmax((value * (1 + s)).astype(np.float64), c) for s in (-1e-18, 1e-18))
    for k in np.flatnonzero(low != high):
        x, y, z = (Fraction(float(v[k])) for v in (a, b, c))
        t = x + y - z
        high[k] = float(z + z * t * t / (4 * x * y - t * t)) if t > 0 else c[k]
    return high


def _reduced(kind, n, edges, square, triangles, value, max_dim, r):
    """Bars by dimension. Edges and triangles are sorted, triangles are rows of edges."""
    unit = (lambda v: float(np.float32(math.sqrt(v)))) if kind == "rips" else (
        lambda v: float(np.float32(math.sqrt(v) / 2)))
    parent = list(range(n))

    def find(v):
        while parent[v] != v:
            v = parent[v]
        return v

    h0, h1, joins = [], [], set()
    for e, (i, j) in enumerate(edges):
        i, j = find(i), find(j)
        if i != j:
            parent[i] = j
            joins.add(e)
            h0.append((0.0, unit(square[e])))
    h0 += [(0.0, INF)] * (n - len(h0))
    # Reduce coboundaries as bits, the first triangle in the highest one.
    count, pivots = len(triangles), {}
    order = np.argsort(triangles.ravel(), kind="stable")
    starts = np.searchsorted(triangles.ravel()[order], np.arange(len(edges) + 1))
    for e in range(len(edges) - 1, -1, -1):
        if e in joins:
            continue
        bits = np.zeros(count, np.uint8)
        bits[order[starts[e]:starts[e + 1]] // 3] = 1
        column = int.from_bytes(np.packbits(bits).tobytes(), "big") >> (-count % 8)
        while column and count - column.bit_length() in pivots:
            column ^= pivots[count - column.bit_length()]
        death = INF
        if column:
            pivots[count - column.bit_length()] = column
            death = unit(value[count - column.bit_length()])
        if unit(square[e]) < death:
            h1.append((unit(square[e]), death))
    if max_dim == 1:
        return sorted(h0), sorted(h1)
    assert max_dim == 2
    # Reduce ordinary simplex boundaries, indexing faces by their vertices.
    index = {tuple(sorted({v for e in row for v in edges[e]})): t
             for t, row in enumerate(triangles)}
    lengths = dict(zip(edges, square))
    columns = []
    for simplex in combinations(range(n), 4):
        faces = [index.get(face, -1) for face in combinations(simplex, 3)]
        if min(faces) >= 0:
            ball = value[max(faces)]
            if kind == "cech":
                ball = _tetrahedron([lengths[e] for e in combinations(simplex, 2)], ball)
                if not _below(kind, float(ball), r):
                    continue
            columns.append((ball, faces))
    basis, h2 = {}, []
    for ball, faces in sorted(columns):
        column = sum(1 << t for t in faces)
        while column and column.bit_length() - 1 in basis:
            column ^= basis[column.bit_length() - 1]
        if column:
            birth = column.bit_length() - 1
            assert birth not in pivots
            basis[birth] = column
            if unit(value[birth]) < unit(ball):
                h2.append((unit(value[birth]), unit(ball)))
    for t in range(count):
        if t not in pivots and t not in basis:
            h2.append((unit(value[t]), INF))
    return sorted(h0), sorted(h1), sorted(h2)


def full_complex(kind: str, x: torch.Tensor, r: float = INF, max_dim: int = 1):
    """Bars below radius r by full simplex reduction, with float64 values."""
    x = x.double().cpu().numpy()
    n = len(x)
    square = np.zeros((n, n))
    for axis in x.T:
        square += (axis[:, None] - axis) ** 2
    i, j = np.triu_indices(n, 1)
    keep = _below(kind, square[i, j], r)
    i, j = i[keep], j[keep]
    order = np.argsort(square[i, j], kind="stable")
    i, j = i[order], j[order]
    rank = np.full((n, n), -1)
    rank[i, j] = rank[j, i] = np.arange(len(i))
    a, b, c = np.array(list(combinations(range(n), 3)), dtype=int).reshape(-1, 3).T
    triangles = np.stack((rank[a, b], rank[a, c], rank[b, c]), 1)
    triangles = triangles[(triangles >= 0).all(1)]
    low, middle, value = np.sort(square[i, j][triangles], axis=1).T
    if kind == "cech":
        value = _balls(low, middle, value)
        keep = _below(kind, value, r)
        triangles, value = triangles[keep], value[keep]
    order = np.argsort(value, kind="stable")
    return _reduced(kind, n, list(zip(i.tolist(), j.tolist())), square[i, j],
                    triangles[order], value[order], max_dim, r)


def exact_complex(kind: str, x, r: float = INF, max_dim: int = 1):
    """The same with rational numbers."""
    x = [[Fraction(float(v)) for v in p] for p in np.asarray(x, np.float32)]
    n = len(x)
    square = {e: sum((a - b) ** 2 for a, b in zip(x[e[0]], x[e[1]]))
              for e in combinations(range(n), 2)}
    edges = sorted((v, e) for e, v in square.items() if _below(kind, float(v), r))
    rank = {e: k for k, (_, e) in enumerate(edges)}
    triangles = []
    for t in combinations(range(n), 3):
        a, b, c = sorted(square[e] for e in combinations(t, 2))
        value = c
        if kind == "cech" and a + b > c:
            value = 4 * a * b * c / (4 * a * b - (a + b - c) ** 2)
        if _below(kind, float(c), r) and _below(kind, float(value), r):
            triangles.append((value, [rank[e] for e in combinations(t, 2)]))
    triangles.sort()
    return _reduced(kind, n, [e for _, e in edges], [v for v, _ in edges],
                    np.array([t for _, t in triangles], dtype=int).reshape(-1, 3),
                    [v for v, _ in triangles], max_dim, r)


def bars(diagrams):
    """Diagrams in the form of the references."""
    return tuple(sorted(map(tuple, d.tolist())) for d in diagrams)
