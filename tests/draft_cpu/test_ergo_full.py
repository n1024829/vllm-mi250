"""Exercise the full-bank CPU machinery without the trained checkpoint."""

import numpy as np
import pytest
import torch

from vllm_cdna2.models.ergo import ergo_full as full


def fixture():
    gen = torch.Generator().manual_seed(56)
    w = {
        "gate_kernel": torch.randn(128, 16, generator=gen).bfloat16(),
        "router_bias": torch.linspace(-0.75, 0.04, 16),
        "expert_output_norm.scale": torch.rand(16, 128, generator=gen),
        "shared_expert_output_norm.scale": torch.rand(128, generator=gen),
    }
    for key, n, k in (("up_proj", 64, 128), ("down_proj", 128, 64)):
        w[key] = torch.randint(256, (16, n, k // 2), generator=gen, dtype=torch.uint8)
        w[key + "_scale"] = torch.randint(120, 124, (16, n, k // 32), generator=gen, dtype=torch.uint8)
        w["shared_" + key] = (torch.randint(-2, 3, (128, 128), generator=gen) / 16).bfloat16()
    return w


@torch.inference_mode()
@pytest.mark.parametrize("repeat", [1, 17])
def test_real_router_disjoint_and_repeated(repeat):
    w = fixture()
    x, groups = full.coverage(w["gate_kernel"])
    if repeat > 1:
        x = x[:1].repeat(repeat, 1)
        groups = None
    model = full.eager.build(w)
    expected = full.eager.observe(model, x)
    info = full.check_routes(expected, w["router_bias"], groups)
    assert info["active"] == (16 if repeat == 1 else 8)
    assert info["max_rows"] == repeat
    actual = full.forward(x, w)
    checks = full.ergo_layer.compare(expected, actual)
    assert len(checks) == 13 and not any(c["different"] for c in checks.values())
    assert model.experts.up_proj.visits == sorted(set(expected["ids"].flatten().tolist()))
    assert full.snapshot(x, actual)["mlp"].dtype == np.uint16
    with pytest.raises(ValueError, match="Coverage"):
        full.check_routes(actual, w["router_bias"], torch.zeros_like(actual["ids"]))


def test_lazy_bank_preserves_global_ids_signs_and_axes():
    raw = np.full((256, 2, 16), 0x80, np.uint8)
    raw[255, 1, 0] = 0x1F
    scales = np.full((256, 2, 1), 127, np.uint8)
    bank = full.eager.Bank(raw, scales)
    assert bank[255].shape == (32, 2)
    assert bank[255][:2, 1].tolist() == [-6.0, 0.5]
    assert bank[0][:2, 1].signbit().tolist() == [False, True]
    for bad in (-1, 256):
        with pytest.raises(IndexError):
            bank[bad]
    scales[255, 0] = 255
    with pytest.raises(ValueError, match="Reserved"):
        bank[255]
    scales[255, 0] = 127
    scales[255, 1] = 254
    with pytest.raises(ValueError, match="Nonfinite"):
        bank[255]


def test_route_rejects_invalid_input():
    w = fixture()
    for x in (
        torch.ones((1, 128)),
        torch.empty((0, 128)).bfloat16(),
        torch.full((1, 128), torch.nan).bfloat16(),
        torch.ones((2, 64)).bfloat16(),
    ):
        with pytest.raises(ValueError, match="finite matrix"):
            full.route(x, w)
