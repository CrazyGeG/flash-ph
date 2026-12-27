"""Precision and layout contracts for public queries."""

import math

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
