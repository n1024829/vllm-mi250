"""Numerical decode and fallback contracts with CPU host implementations of launches."""

import sys
from types import SimpleNamespace as NS

import pytest
import torch

from vllm_cdna2.models import mistral5_nano as nano
from vllm_cdna2.models.mistral5_nano import finalist_model as fm
from vllm_cdna2.models.mistral5_nano.ordered_sigmoid import vector_softmax


@pytest.mark.parametrize("name", fm.PLANS)
def test_causal_expansion_and_scheduled_geometry(monkeypatch, name):
    plan = fm.Plan(name, *fm.PLANS[name])
    n = plan.rows
    q = torch.ones((n, 16, 256), dtype=torch.bfloat16)
    rows = torch.zeros((n, 128, 528), dtype=torch.uint8)
    rows[:, :, :256] = 1
    rows[:, :, 256:512] = torch.arange(n, dtype=torch.uint8)[:, None, None] + 2
    rows[:, :, 512:].view(torch.float32).fill_(0.5)
    lengths = torch.arange(125, 125 + n)
    live = torch.arange(128)[None, :] < lengths[:, None]
    rows[:, :, 256:512].masked_fill_(~live[:, :, None], 255)

    def score(x, v, s, extent, count, **opts):
        assert opts == dict(num_warps=8, num_stages=1, enable_fp_fusion=False)
        assert extent.tolist() == lengths.tolist() and count == 128
        s.copy_(x.float() @ v[:, :, :256].transpose(1, 2) / 16)

    def mix(a, v, y, extent, count, **opts):
        assert opts == dict(num_warps=4, num_stages=1, enable_fp_fusion=False)
        assert (a == vector_softmax(torch.full_like(a, 8.0), live)).all()
        y.copy_(a @ v[:, :, 256:])

    monkeypatch.setitem(
        sys.modules, nano.__name__ + ".ordered_attention", NS(_score={(n, 16): score}, _mix={(n, 16): mix})
    )
    out = fm.sparse(plan, q, rows, live, torch.arange(256, dtype=torch.float32))
    assert torch.equal(out, (1 + torch.arange(n)[:, None, None] * 0.5).expand_as(out).bfloat16())


@pytest.mark.parametrize("name", fm.PLANS)
def test_row_major_projector_binding(monkeypatch, name):
    plan = fm.Plan(name, *fm.PLANS[name])

    def tensor(*shape):
        return NS(shape=shape, is_cuda=True, is_contiguous=lambda: True)

    for op, k, n, rep, tile, waves in (
        ("w1", 768, 4096, 10, 16 if name == "c4-narrow" else 32, 1 if name == "c4-narrow" else 2),
        ("w2", 4096, 768, 1, 8, 2),
    ):
        calls = []

        def record(*args, **opts):
            calls.append((args[-4:], opts))

        monkeypatch.setitem(
            sys.modules, nano.__name__ + ".ordered_mx", NS(_expert_four={(10, n // tile): record})
        )
        inputs = (
            tensor(10 // rep, k),
            tensor(512, n, k // 2),
            tensor(512, n, k // 32),
            tensor(1, 10),
            tensor(10, n),
            rep,
        )
        fm.expert(plan.choice(op), *inputs, None)
        assert calls == [((k, n, rep, tile), dict(num_warps=waves, num_stages=1, enable_fp_fusion=False))]
        with pytest.raises(ValueError):
            fm.expert(plan.choice(op), *inputs, True)
