"""Graph lookup and graph reuse on the automatic path."""

import math
import os
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("kind_name", ["Rips", "Cech"])
def test_reuse_first_graph(monkeypatch, kind_name):
    from flash_ph import h1
    from flash_ph.cech import Cech
    from flash_ph.rips_h1 import Rips

    kind = Rips if kind_name == "Rips" else Cech
    # Three real graph edges. A fourth marked pair failed the precise cutoff.
    x = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [4.0, 0.0]])
    ends = torch.tensor([[0, 1], [0, 2], [1, 2], [2, 3]], dtype=torch.int32)
    graph = SimpleNamespace(
        ends=lambda ranks: ends[ranks],
        length=kind.value(torch.tensor([1.0, 1.0, 2.0], dtype=torch.float64)),
    )
    tail = torch.tensor([[1, 3]], dtype=torch.int32)
    squares = torch.tensor([9.0], dtype=torch.float64)
    monkeypatch.setattr(h1, "_first_limit", lambda _: (4.0, tail, squares, None, graph))

    def unexpected(*args):
        pytest.fail("Already sorted graph was enumerated twice")

    monkeypatch.setattr(h1, "_tiles", unexpected)
    result = h1.diagrams(kind, x, math.inf, 0)[0]
    unit = 1.0 if kind_name == "Rips" else 0.5
    assert result[:, 1].tolist() == [unit, unit, 3 * unit, math.inf]


@pytest.fixture
def kernel_device(monkeypatch):
    from flash_ph import graph

    if os.getenv("TRITON_INTERPRET") == "1":
        monkeypatch.setattr(graph, "_TABLE_BLOCKS", 0)
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    pytest.skip("requires CUDA or TRITON_INTERPRET=1")


def test_rank_lookup_accepts_strided_endpoints(kernel_device):
    from flash_ph import h1
    from flash_ph.rips_h1 import Rips

    x = torch.tensor([[0.0], [1.0], [3.0], [7.0]], device=kernel_device)
    g = h1._graph(Rips, x, 100.0)
    i, j = g.ends(slice(len(g.length))).T
    assert i.stride() == j.stride() == (2,)
    assert g.ranks(i, j).tolist() == list(range(6))


def test_graph_skips_empty_lookup_table(kernel_device, monkeypatch):
    from flash_ph import graph, h1
    from flash_ph.rips_h1 import Rips

    x = torch.tensor([[0.0], [1.0], [3.0], [7.0]], device=kernel_device)
    monkeypatch.setattr(graph, "_TABLE_BLOCKS", 16)
    g = h1._graph(Rips, x, 0.01)
    assert len(g.length) == len(g.order) == 0
    assert g.table.numel() == g.sides.numel() == 0


def test_projection_in_small_batches(kernel_device, monkeypatch):
    from flash_ph import h1, h2, rips_h2
    from flash_ph.rips_h1 import Rips
    from flash_ph.testing.reference import bars, full_complex

    eye = torch.eye(3, device=kernel_device)
    x = torch.cat((eye, -eye))
    g = h1._graph(Rips, x, math.inf)
    ends = g.ends(slice(len(g.length)))
    search = rips_h2.search(g, ends, math.inf, len(ends) + 1)
    single = h2._flow(g, ends, search, search.cells)
    assert len(single) > 0
    cells = search.cells.repeat(5, 1)
    stride = len(search.cells) << 32
    expected = torch.cat([single + stride * i for i in range(5)])
    monkeypatch.setattr(h1, "_MAX_ENTRIES", 8)
    monkeypatch.setattr(h2, "_STACK", 4)
    assert torch.equal(h2._flow(g, ends, search, cells), expected)
    assert bars(h1.diagrams(Rips, x, math.inf, 2)) == full_complex("rips", x, math.inf, 2)
