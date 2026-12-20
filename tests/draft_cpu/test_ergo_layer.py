"""CPU-only checks of compact routing and comparison against the stock eager MoE."""

import pytest
import torch

from tests.helpers.ergo_layer_impact import replace
from vllm_cdna2.models.ergo import ergo_layer as layer
from vllm_cdna2.models.ergo import ergo_layer_reference as eager


def fixture():
    experts = [0, 2, 4, 6, 8, 9, 12, 15]
    gen = torch.Generator().manual_seed(51)
    w = {
        "gate_kernel": torch.zeros(128, 16, dtype=torch.bfloat16),
        "router_bias": torch.full((16,), -4.0),
        "expert_output_norm.scale": 1 + torch.arange(8)[:, None].expand(8, 128).float() / 8,
        "shared_expert_output_norm.scale": torch.ones(128),
    }
    w["gate_kernel"][0, experts] = torch.arange(8).bfloat16() / 4
    w["router_bias"][experts] = torch.tensor([2.0, 0.0, 1.0, 4.0, 7.0, 3.0, 6.0, 5.0])
    for name, n, k in (("up_proj", 64, 128), ("down_proj", 128, 64)):
        w[name] = torch.randint(256, (8, n, k // 2), generator=gen, dtype=torch.uint8)
        w[name + "_scale"] = torch.randint(120, 124, (8, n, k // 32), generator=gen, dtype=torch.uint8)
        w["shared_" + name] = (torch.randint(-2, 3, (128, 128), generator=gen) / 16).bfloat16()
    x = (1 - torch.arange(128) % 3).view(1, -1).bfloat16()
    return x, w, experts


@torch.inference_mode()
def test_eager_vs_packed_checks_intermediates_and_negative_controls():
    x, w, experts = fixture()
    model = eager.build(w, experts)
    expected = eager.observe(model, experts, x)
    actual = layer.forward(x, w, experts)
    checks = layer.compare(expected, actual)
    assert len(checks) == 14 and all(row["different"] == 0 for row in checks.values())
    assert torch.equal(torch.tensor(experts)[actual["local"]], actual["ids"])
    assert expected["ids"].tolist() != [experts]
    assert torch.equal(actual["activation"], actual["up"].relu().square())
    assert all(layer.controls(expected).values())
    assert set(eager.projections_fp64(model, x, expected)) == {"up", "down", "shared_up", "shared_down"}
    actual["activation"][2, 3] += 1
    changes = layer.compare(expected, actual)
    assert changes["activation"]["first"]["index"] == (2, 3)
    assert changes["mlp"]["different"] == 0


@torch.inference_mode()
def test_unsupported_route_is_never_redirected_to_a_staged_expert():
    x, w, experts = fixture()
    w["router_bias"][1] = 100
    with pytest.raises(ValueError, match="different expert"):
        layer.forward(x, w, experts)
    model = eager.build(w, experts)
    with pytest.raises(ValueError, match="unstaged"):
        eager.observe(model, experts, x)
    assert not model.experts._forward_pre_hooks
    with pytest.raises(ValueError, match="BF16"):
        layer.route(x.float(), w, experts)


def test_reserved_scale_and_wrong_nibble_order(monkeypatch):
    w = torch.full((1, 2, 16), 0x91, dtype=torch.uint8)
    s = torch.full((1, 2, 1), 127, dtype=torch.uint8)
    decoded = eager.decode_checked(w, s)
    assert decoded[0, :2, 0].tolist() == [0.5, -0.5]
    with pytest.raises(ValueError, match="reserved"):
        eager.decode_checked(w, s.fill_(255))
    original = eager.packed_cpu.decode
    monkeypatch.setattr(eager.packed_cpu, "decode", lambda p, v, a: original(p, (v << 4) | (v >> 4), a))
    with pytest.raises(ValueError, match="decode mismatch"):
        eager.decode_checked(w, s.fill_(127))


def test_nonfinite_and_missing_checks_fail_closed():
    x = torch.ones(1, 4).bfloat16()
    with pytest.raises(ValueError, match="Missing"):
        layer.compare({"up": x}, {})
    with pytest.raises(ValueError, match="Invalid"):
        layer.compare({"down": x}, {"down": x * float("nan")})


def test_impact_substitutions_require_matching_coordinates_and_values():
    original = torch.zeros((1, 4), dtype=torch.bfloat16)
    higher = original.clone()
    higher[0, 2] = 1
    row = dict(row=0, column=2, eager=0, fp64=1, actual=0.5)
    assert replace(original, higher, [row])[0, 2].item() == 0.5
    assert not original.any()
    for invalid in ([], [row, row], [dict(row, fp64=0.25)], [dict(row, column=1)], [dict(row, actual=0.1)]):
        with pytest.raises(ValueError):
            replace(original, higher, invalid)
