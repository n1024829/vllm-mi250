"""Exercise the installed projector through the dense launcher without device allocations."""

import weakref
from types import SimpleNamespace

import pytest
import torch

from vllm_cdna2.models.mistral5 import mistral5_launch
from vllm_cdna2.models.mistral5_nano import signed_panels
from vllm_cdna2.models.mistral5_nano.short_graph import _panel_plan
from vllm_cdna2.models.mistral5_nano.weights import MX, Bank


def tensor(*shape, dtype=torch.uint8):
    return torch.empty(shape, dtype=dtype, device="meta")


@pytest.fixture
def bank(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setattr(torch.Tensor, "data_ptr", lambda t: id(t))
    model = Bank.__new__(Bank)
    torch.nn.Module.__init__(model)
    model.stable_cpu = model.precise_bf16 = False
    model.serial_projections = True
    model.shared = object()
    model.values = {
        name + ".weight": MX(tensor(n, k), tensor(n, k // 32), "trunc_signed")
        for name, (n, k) in _panel_plan()
    }
    return model


@pytest.mark.parametrize("tail", [384, 504])
def test_installed_signed_windows(bank, monkeypatch, tail):
    packed = []
    calls = []
    prepared = []
    fallback = []

    class Pack:
        def __getitem__(self, grid):
            def run(w, codes, scratch, n, k, **options):
                assert options == signed_panels.OPTIONS and grid == (n // 64, k // 32)
                assert scratch.shape == (k // 4, n, 4) and scratch.dtype == torch.bfloat16
                assert w is item.raw and codes is item.codes
                packed.append(weakref.ref(scratch))

            return run

    class Tile:
        def __getitem__(self, grid):
            def run(inputs, weights, out, rows, n, k, prefix, last, bt, bn, **options):
                assert options == signed_panels.OPTIONS and (bt, bn) == (16, 16)
                assert weights is packed[-1]() and prefix + 2 * last == k
                assert inputs.shape == (k // 4, rows, 4) and inputs.is_contiguous()
                assert out.shape == (rows, n) and out.dtype == inputs.dtype == torch.bfloat16
                assert grid == ((rows + 15) // 16, n // 16)
                packed.append(weakref.ref(inputs))
                calls.append((rows, n, k))

            return run

    def prepare(x, table, scratch, *, activate, mx):
        assert mx and scratch is not x and scratch.shape == x.shape
        assert activate == name.endswith(".w2")
        assert table is (bank.shared if activate else x)
        prepared.append(len(x))

    monkeypatch.setattr(mistral5_launch, "prepare", prepare)
    monkeypatch.setattr(signed_panels, "_pack", Pack())
    monkeypatch.setattr(signed_panels, "_panels", Tile())
    projectors = signed_panels.bind(bank.values)
    bank.ordered = SimpleNamespace(project=lambda x, *args: fallback.append(len(x)), signed_panels=projectors)
    plan = _panel_plan()
    assert len(projectors) == len(plan) == 80
    for t in [512] * 7 + [tail]:
        for name, (n, k) in plan:
            item = bank[name + ".weight"]
            bank.linear(tensor(t, k, dtype=torch.bfloat16), name, activate=name.endswith(".w2"))
            assert calls[-1] == (t, n, k)
    assert len(calls) == 640 and [c[0] for c in calls] == prepared
    assert not fallback and len(packed) == 1280 and all(ref() is None for ref in packed)
    for t in (1, 17, 383):
        bank.linear(tensor(t, k, dtype=torch.bfloat16), name, activate=name.endswith(".w2"))
    name = "other"
    bank.values["other.weight"] = item
    bank.linear(tensor(512, k, dtype=torch.bfloat16), name)
    bank.ordered.signed_panels = None
    name = plan[-1][0]
    bank.linear(tensor(512, k, dtype=torch.bfloat16), name, activate=name.endswith(".w2"))
    assert fallback == [1, 17, 383, 512, 512] and len(calls) == 640


def test_binding_and_layout_faults(bank):
    name, (n, k) = _panel_plan()[0]
    item = bank[name + ".weight"]
    project = signed_panels.bind(bank.values)[name]
    x = tensor(384, k, dtype=torch.bfloat16)
    y = tensor(384, n, dtype=torch.bfloat16)
    w, s = item.raw, item.codes
    for raw, codes, ids, mode in (
        (w, s, s, "lookup"),
        (w, s, w, "trunc_signed"),
        (w.clone(), s, s, "trunc_signed"),
        (w, s.clone(), s, "trunc_signed"),
    ):
        with pytest.raises(RuntimeError, match="binding"):
            project(x, raw, codes, ids, y, mode)
    for bad in (x.float(), x.t().contiguous().t(), x[:383], tensor(513, k, dtype=torch.bfloat16)):
        with pytest.raises(ValueError, match="panel"):
            project(bad, w, s, s, y, "trunc_signed")
    other = next(key for key, v in bank.values.items() if v.raw is not w and v.raw.shape == w.shape)
    for invalid in (
        None,
        bank[other],
        MX(w, s, "lookup"),
        MX(w, s[:, 1:], "trunc_signed"),
        MX(w.float(), s, "trunc_signed"),
    ):
        with pytest.raises(ValueError, match="pair"):
            signed_panels.bind({**bank.values, name + ".weight": invalid})
