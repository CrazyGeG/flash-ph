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


def _reduced(kind, n, edges, square, triangles, value):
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
    return sorted(h0), sorted(h1)


def full_complex(kind: str, x: torch.Tensor, r: float = INF):
    """Bars from all edges and triangles of radius below r, with float64 values."""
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
        # Squared diameters of the smallest balls.
        t = (middle - value) + low
        with np.errstate(all="ignore"):
            ball = 4 * low * middle * value / (4 * low * middle - t * t)
        value = np.where(t > 0, np.fmax(ball, value), value)
        keep = _below(kind, value, r)
        triangles, value = triangles[keep], value[keep]
    order = np.argsort(value, kind="stable")
    return _reduced(kind, n, list(zip(i.tolist(), j.tolist())), square[i, j],
                    triangles[order], value[order])


def exact_complex(kind: str, x, r: float = INF):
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
                    [v for v, _ in triangles])


def bars(diagrams):
    """Diagrams in the form of the references."""
    return tuple(sorted(map(tuple, d.tolist())) for d in diagrams)
