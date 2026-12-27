"""CPU safety checks for the single-request graph replay study."""

from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch


@pytest.fixture
def graph(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from vllm_cdna2.models.mistral5_nano import ordered_graph

    return ordered_graph


def metadata():
    return NS(
        non_spec_state_indices_tensor=torch.tensor([2], dtype=torch.int32),
        spec_state_indices_tensor=None,
        non_spec_token_indx=None,
        non_spec_query_start_loc=torch.tensor([0, 1]),
        has_initial_state=torch.tensor([True]),
    )


@pytest.mark.parametrize(
    "key,value",
    [
        ("non_spec_state_indices_tensor", [0]),
        ("non_spec_state_indices_tensor", [8]),
        ("non_spec_query_start_loc", [0, 2]),
        ("spec_state_indices_tensor", [1]),
        ("non_spec_token_indx", [1]),
        ("has_initial_state", [False]),
    ],
)
def test_slot_rejects_invalid_inputs(graph, key, value):
    m = metadata()
    assert graph.slot(m, 8).tolist() == [2]
    setattr(m, key, torch.tensor(value))
    with pytest.raises(ValueError):
        graph.slot(m, 8)


def test_slot_scoped_writes(graph, monkeypatch):
    def apply(w, p, x, h, m):
        return x + 1, h + 2, m[None] + 3

    monkeypatch.setattr(graph.model, "gdp_window", apply)
    conv = torch.zeros(4, 3, 6).transpose(1, 2)
    mem = torch.zeros(4, 3, 2, 1)
    result = graph.recurrent_one(None, "", torch.zeros(1, 2), (conv, mem), torch.tensor([2]))
    assert torch.all(result == 1) and torch.all(conv[2] == 2) and torch.all(mem[2] == 3)
    assert not conv[[0, 1, 3]].any() and not mem[[0, 1, 3]].any()


def test_storage_refresh_and_reallocation_guard(graph):
    layers = {i: k for i, k, _ in graph.layers() if k != "-"}
    m = metadata()
    s = graph.Batch(torch.tensor([[3]]), torch.tensor([51]), torch.tensor([0]), torch.tensor([4]), 4)
    buffers = {
        i: (torch.zeros(5, 2), torch.zeros(5, 2))
        if k == "M"
        else NS(p=16, cache=torch.zeros(6, 16, 660, dtype=torch.uint8))
        for i, k in layers.items()
    }

    def lookup(i):
        return buffers[i], m if layers[i] == "M" else s

    inputs = graph.Buffers()
    first = inputs.update(lookup)
    m.non_spec_state_indices_tensor.fill_(3)
    s.ends.fill_(5)
    s.slots.fill_(52)
    second = inputs.update(lookup)
    for i, k in layers.items():
        old, new = first[i][1], second[i][1]
        assert old is new
        if k == "M":
            assert new.item() == 3
        else:
            assert new.slots.item() == 52 and new.ends.item() == 5
    s.maximum = 129
    s.table = torch.zeros((1, 9), dtype=torch.int32)
    with pytest.raises(ValueError, match="short single-user"):
        inputs.update(lookup)
    s.maximum = 5
    s.table = torch.tensor([[3]])
    i = next(i for i, k in layers.items() if k == "M")
    buffers[i] = tuple(x.clone() for x in buffers[i])
    with pytest.raises(ValueError, match="reallocated"):
        inputs.update(lookup)


def test_graph_refuses_observer_or_draft(graph):
    bank = NS(serial_projections=True, observer=lambda: None)
    target = NS(tp=1, draft=False, model=bank)
    with pytest.raises(ValueError, match="target-only"), graph.replay(target):
        pass
    bank.observer = None
    target.draft = True
    with pytest.raises(ValueError, match="target-only"), graph.replay(target):
        pass


def test_permuted_live_slots(graph, monkeypatch):
    def window(bank, p, x, past, state):
        return x + state, past + x, state[None] + x

    monkeypatch.setattr(graph.model, "gdp_window", window)
    conv = torch.zeros(6, 3, 1)
    memory = torch.arange(6.0)[:, None]
    x = torch.arange(4.0)[:, None]
    for ids in ([4, 2, 1, 3], [2, 5, 4, 1]):
        meta = NS(
            non_spec_state_indices_tensor=torch.tensor(ids),
            spec_state_indices_tensor=None,
            non_spec_query_start_loc=torch.arange(5),
            non_spec_token_indx=None,
            has_initial_state=torch.ones(4, dtype=torch.bool),
        )
        slots = graph.slot(meta, 6, rows=4)
        expected = memory.clone()
        expected[slots] += x
        result = graph.recurrent_one(None, "", x, (conv, memory), slots)
        assert torch.equal(memory, expected)
        assert torch.equal(result, expected[slots])
    meta.non_spec_state_indices_tensor[0] = 1
    with pytest.raises(ValueError):
        graph.slot(meta, 6, rows=4)
