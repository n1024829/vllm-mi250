"""Controls for the separate, CPU-only numerical investigation."""

from pathlib import Path

import pytest
import torch

from vllm_cdna2.models.mistral5_nano.nano_full import CASES


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from vllm_cdna2.models.mistral5_nano import guest_cpu, precision_replay, router_probe

    return guest_cpu, precision_replay, router_probe


def test_frozen_difference_includes_all_cases(offline):
    guest, _, _ = offline
    frozen = {k: dict(tokens=[2], scores=[-0.5], finish="stop") for k in CASES}
    rows = {k: [dict(ids=[2, 5], scores=[-0.5, -1.0])] for k in CASES}
    assert guest.difference(rows, frozen) == []
    rows["maths"][0]["scores"][0] -= 0.134
    rows["json"][0]["ids"] = [5, 2]
    assert {x["case"] for x in guest.difference(rows, frozen)} == {"maths", "json"}
    rows.pop("code")
    with pytest.raises(ValueError):
        guest.difference(rows, frozen)


def test_only_the_convolution_changes(offline):
    _, precision, _ = offline
    f = precision.model.F
    original = f.silu
    conv = torch.linspace(-4.0, 4.0, 16896, dtype=torch.float64)[None]
    gate = conv[:, :1536].reshape(1, 24, 64)
    with precision.native_conv_silu():
        assert torch.equal(f.silu(conv), original(conv.float()).double())
        assert not torch.equal(f.silu(conv), original(conv))
        assert torch.equal(f.silu(gate), original(gate))
        assert torch.equal(f.silu(conv.float()), original(conv.float()))
    assert f.silu is original


def test_fixed_router_input_tie_and_bias(offline):
    _, _, probe = offline
    x = torch.ones(1, 4, dtype=torch.bfloat16)
    w = torch.zeros(16, 4, dtype=torch.bfloat16)
    bias = torch.zeros(16)
    bias[-1] = 1
    result = probe.evaluate(x, w, bias)
    assert result["native"] == result["wide"]
    assert result["native"]["ids"] == [15, *range(9)]
    assert result["native"]["runner"] == 9 and result["native"]["gap"] == 0
    with pytest.raises(ValueError, match="One request"):
        probe.evaluate(x.repeat(2, 1), w, bias)
