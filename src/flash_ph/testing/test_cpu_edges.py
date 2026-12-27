"""CPU edge enumeration against direct float64 differences."""

import math

import numpy as np
import pytest
import torch

from flash_ph import rips_persistence
from flash_ph.rips import _cpu_edge_enumerate


@pytest.mark.parametrize("n", [23, 256, 731])
def test_upper_triangle_and_edge_budget(n):
    # The largest case crosses a full batch of 2**18 edges.
    gen = torch.Generator().manual_seed(21)
    x = torch.randint(-8, 9, (4, n), generator=gen).float().T
    x[:, 1] *= 3
    x[-1] = x[0]
    i, j = np.triu_indices(n, 1)
    square = np.zeros(len(i))
    for axis in x.double().numpy().T:
        square += (axis[i] - axis[j]) ** 2
    lengths = np.sqrt(square)
    for cutoff in (0.0, 1e-250, 4.0, math.nextafter(4.0, math.inf), math.inf):
        keep = lengths < cutoff
        count = int(keep.sum())
        u, v, d = _cpu_edge_enumerate(x, n, cutoff, max_edges=count)
        np.testing.assert_array_equal(u.numpy(), i[keep])
        np.testing.assert_array_equal(v.numpy(), j[keep])
        np.testing.assert_array_equal(d.numpy(), lengths[keep].astype(np.float32))
        if count:
            with pytest.raises(MemoryError, match="max_simplices"):
                _cpu_edge_enumerate(x, n, cutoff, max_edges=count - 1)


def test_cpu_diagrams_do_not_need_adjacency(monkeypatch):
    from flash_ph import rips

    def unexpected(*args):
        pytest.fail("Unused CPU vertex adjacency was built")

    monkeypatch.setattr(rips, "_build_vertex_csr", unexpected)
    x = torch.cat((torch.eye(3), -torch.eye(3)))
    assert rips_persistence(x, math.inf, 2)[2].tolist() == [[float(np.float32(math.sqrt(2))), 2.0]]
