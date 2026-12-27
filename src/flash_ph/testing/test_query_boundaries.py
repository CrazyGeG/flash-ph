"""Precision and layout contracts for public queries."""

import math
import os

import numpy as np
import pytest
import torch

from flash_ph import (
    RipsComplex,
    auto_threshold,
    enclosing_radius,
    rips_apparent_pairs,
    rips_decomposition,
    rips_persistence,
    rips_persistence_pairs,
    threshold,
)


def _square():
    return torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=torch.float32)


def test_betti_at_and_around_endpoints():
    r = RipsComplex(_square(), math.inf)
    r.compute_persistence()
    for v in (1.0, r.persistence_intervals_in_dimension(1)[0, 1]):
        for at in (math.nextafter(v, 0), float(v), math.nextafter(v, math.inf)):
            expected = [
                sum(a <= at < b for a, b in r.persistence_intervals_in_dimension(d)) for d in (0, 1)
            ]
            assert r.persistent_betti_numbers(at, at) == expected


def test_just_beyond_enclosing_radius():
    r = enclosing_radius(_square())
    h1 = rips_persistence(_square(), math.nextafter(r, math.inf))[1]
    assert torch.equal(h1, rips_persistence(_square(), math.inf)[1])
    assert r == math.sqrt(2)
    assert torch.isinf(rips_persistence(_square(), r)[1][0, 1])


@pytest.fixture(params=["cpu", "cuda"])
def threshold_device(request, monkeypatch):
    if request.param == "cuda":
        if os.environ.get("TRITON_INTERPRET") == "1":
            from flash_ph.edges import tile_distances

            monkeypatch.setattr(threshold, "_tile_distances", tile_distances)
            return "cpu"
        if not torch.cuda.is_available():
            pytest.skip("requires CUDA or TRITON_INTERPRET=1")
    return request.param


@pytest.mark.parametrize("points", [
    # A tree reduction can add the first and third squares before the second.
    [[0, 0, 0], [3, 27, 2**29]],
    # A fused final multiply-add also makes the result one ulp too low.
    [[0, 0, 9], [0, 2**29, 2**29]],
])
def test_threshold_coordinate_order(threshold_device, points):
    x = torch.tensor(points, device=threshold_device, dtype=torch.float32)
    a, b, c = (float(u - v) for u, v in zip(*points))
    ordered = math.sqrt((a * a + b * b) + c * c)
    assert enclosing_radius(x) == auto_threshold(x, k=1) == ordered
    at = rips_persistence(x, ordered, 0)[0]
    above = rips_persistence(x, math.nextafter(ordered, math.inf), 0)[0]
    assert torch.isposinf(at[:, 1]).sum().item() == 2
    assert torch.isposinf(above[:, 1]).sum().item() == 1


@pytest.mark.parametrize("n", [33, 257])
def test_threshold_strided_partial_tiles(threshold_device, n):
    g = torch.Generator().manual_seed(19)
    x = torch.randn(n, 6, generator=g, device="cpu")
    y = torch.randn(3, n + 2, generator=g, device="cpu")
    x, y = x.to(threshold_device)[:, ::2], y.to(threshold_device).T
    actual = threshold._tile_distances(x, y)
    expected = np.zeros((len(x), len(y)), dtype=np.float64)
    for a, b in zip(x.cpu().double().numpy().T, y.cpu().double().numpy().T):
        delta = a[:, None] - b[None, :]
        expected += delta * delta
    assert actual.dtype == torch.float64 and actual.device == x.device
    np.testing.assert_array_equal(actual.cpu().numpy(), np.sqrt(expected))


def test_extreme_thresholds():
    x = torch.tensor([[-3e38], [3e38]], dtype=torch.float32)
    expected = float(x[1, 0]) - float(x[0, 0])
    assert auto_threshold(x, k=1) == expected
    assert enclosing_radius(x) == expected


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_half_default_does_not_change_threshold_helpers(dtype):
    x = torch.tensor([[0.0], [1.0], [3.0]], dtype=torch.float32)
    old = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        assert auto_threshold(x, k=1, percentile=100) == 2.0
        assert enclosing_radius(x) == 2.0
    finally:
        torch.set_default_dtype(old)


def test_reversed_view():
    x = _square().numpy()[::-1]
    for a, b in zip(rips_persistence(x, 1.1), rips_persistence(x.copy(), 1.1)):
        assert torch.equal(a, b)
    for query in (rips_persistence_pairs, rips_apparent_pairs):
        a, b = query(x, 1.1), query(x.copy(), 1.1)
        assert [t.as_dict() for t in a] == [t.as_dict() for t in b]
    assert rips_decomposition(x, 1.1).simplices == rips_decomposition(x.copy(), 1.1).simplices


def test_tiled_thresholds():
    x = torch.randint(-5, 6, (17, 3), generator=torch.Generator().manual_seed(422)).float()
    x[1] = x[2]
    d = torch.cdist(x.double(), x.double(), compute_mode="donot_use_mm_for_euclid_dist")
    radius = float(d.amax(1).amin())
    d.fill_diagonal_(math.inf)
    ref = d.sort(dim=1).values
    for tile in (1, 3, 9, 17, 22):
        assert threshold._tiled_enclosing_radius(x, tile=tile) == radius
        for k in range(1, len(x)):
            assert torch.equal(threshold._tiled_knn(x, k, tile=tile), ref[:, k - 1])


def test_betti_bounds_match_wide_comparisons():
    from flash_ph.complex import _floor_float32

    endpoints = np.array(
        [
            0.0,
            np.nextafter(np.float32(0), np.float32(1)),
            0.5,
            1.0,
            np.finfo(np.float32).max,
            math.inf,
        ],
        dtype=np.float64,
    )
    for v in endpoints:
        for q in [math.nextafter(v, -math.inf), float(v), math.nextafter(v, math.inf)]:
            bound = _floor_float32(q)
            assert float(np.float32(bound)) == bound
            np.testing.assert_array_equal(endpoints <= q, endpoints <= bound)
            np.testing.assert_array_equal(endpoints > q, endpoints > bound)
