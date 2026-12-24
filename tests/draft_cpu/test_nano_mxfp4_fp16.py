"""CPU contracts and full-width parity for Nano MXFP4 FP16 arithmetic."""

import math

import pytest
import torch

from tests.helpers import expert_arithmetic as shared
from vllm_cdna2.kernels.common.reference.reference import e2m1, e8m0
from vllm_cdna2.models.mistral5_nano import mxfp4_fp16_cpu as fp


def fp_project(x, w, s, out, ids, routing, repeat):
    del ids
    fp.reference(x, w, s, out, routing, repeat)


def test_decode_all_e2m1_codes_and_scale_boundaries():
    for scale, raw, scales in shared.scale_boundary_operands():
        weights, factors = fp.decode_weights(raw, scales)
        codes = torch.stack((raw & 15, raw >> 4), dim=-1).flatten(-2)
        expected = torch.tensor(
            [math.copysign(e2m1(int(code)), -1.0 if int(code) & 8 else 1.0) for code in codes.flatten()],
            dtype=torch.float16,
        ).reshape_as(weights)
        assert torch.equal(weights.view(torch.int16), expected.view(torch.int16))
        assert set(codes.flatten().tolist()) == set(range(16))
        if scale == 255:
            assert factors.isnan().all()
        else:
            value = torch.tensor([e8m0(scale)], dtype=torch.float32)
            assert torch.equal(factors.view(torch.int32), value.view(torch.int32).expand_as(factors))
        if scale == 0:
            assert factors.view(torch.int32).flatten()[0].item() == 0x00400000
    with pytest.raises(ValueError):
        fp.decode_weights(torch.zeros((2, 8), dtype=torch.uint8), torch.zeros((2, 1), dtype=torch.uint8))


def test_decode_preserves_both_zero_signs():
    raw = torch.full((4, 16), 0x88, dtype=torch.uint8)
    raw[0, :] = 0x00
    scales = torch.full((4, 1), 127, dtype=torch.uint8)
    weights, _ = fp.decode_weights(raw, scales)
    assert (weights[0].view(torch.int16) == 0).all()
    assert (weights[1].view(torch.int16) == -32768).all()


def test_shared_fixture_summary_and_fields():
    data = shared.fixture(tokens=2, experts=4, w1=(64, 64), w2=(64, 64), seed=3)
    summary = shared.fixture_summary(data)
    assert summary["scales"] == [127]
    assert shared.expected_routing_count(data["ids"], 4) == data["routing"][1].numel()
    expected = dict(
        w1=torch.zeros(2, 2, dtype=torch.bfloat16),
        w2=torch.zeros(2, 2, dtype=torch.bfloat16),
        combined=torch.zeros(2, 2, dtype=torch.bfloat16),
        dispatch=dict(projection_calls=4),
    )
    actual = {k: v.clone() if torch.is_tensor(v) else dict(v) for k, v in expected.items()}
    shared.compare_outputs(actual, expected)
    actual["w1"][0, 0] = -0.0
    with pytest.raises(ValueError, match="Bit mismatch in w1"):
        shared.compare_outputs(actual, expected)
    assert shared.REAL_SCALE_ATOL == 5e-4 and shared.REAL_SCALE_RTOL == 2**-7
    expected["w1"][0, 0] = torch.tensor(1.0, dtype=torch.bfloat16)
    actual["w1"][0, 0] = torch.tensor(1.0 + 2**-7, dtype=torch.bfloat16)
    shared.compare_outputs(actual, expected, atol=shared.REAL_SCALE_ATOL, rtol=shared.REAL_SCALE_RTOL)
    actual["w1"][0, 0] = torch.tensor(1.0 + 2**-6, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="bound ratio"):
        shared.compare_outputs(actual, expected, atol=shared.REAL_SCALE_ATOL, rtol=shared.REAL_SCALE_RTOL)
    # The absolute floor covers near-zero cancellation residuals.
    expected["w1"][0, 0] = torch.tensor(0.0, dtype=torch.bfloat16)
    actual["w1"][0, 0] = torch.tensor(4e-4, dtype=torch.bfloat16)
    shared.compare_outputs(actual, expected, atol=shared.REAL_SCALE_ATOL, rtol=shared.REAL_SCALE_RTOL)
    actual["w1"][0, 0] = torch.tensor(6e-4, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="exceeds the finite rounding bound"):
        shared.compare_outputs(actual, expected, atol=shared.REAL_SCALE_ATOL, rtol=shared.REAL_SCALE_RTOL)
    # Matching nonfinite positions pass even when finite values use the bound.
    expected["w1"][0, 1] = torch.tensor(float("nan"), dtype=torch.bfloat16)
    actual["w1"][0, 1] = torch.tensor(float("nan"), dtype=torch.bfloat16)
    expected["w1"][0, 0] = torch.tensor(2.0, dtype=torch.bfloat16)
    actual["w1"][0, 0] = torch.tensor(2.0 + 2**-6, dtype=torch.bfloat16)
    shared.compare_outputs(actual, expected, atol=shared.REAL_SCALE_ATOL, rtol=shared.REAL_SCALE_RTOL)
    # A different NaN payload must still fail closed.
    actual["w1"][0, 1] = torch.tensor(0x7FC0, dtype=torch.int16).view(torch.bfloat16)
    expected["w1"][0, 1] = torch.tensor(0x7FC1, dtype=torch.int16).view(torch.bfloat16)
    with pytest.raises(ValueError, match="Nonfinite mismatch"):
        shared.compare_outputs(actual, expected, atol=shared.REAL_SCALE_ATOL, rtol=shared.REAL_SCALE_RTOL)
    actual["w1"][0, 0] = 0.0
    actual["w1"][0, 1] = 0.0
    expected["w1"][0, 0] = 0.0
    expected["w1"][0, 1] = 0.0
    actual["dispatch"] = dict(projection_calls=3)
    with pytest.raises(ValueError, match="Dispatch mismatch"):
        shared.compare_outputs(actual, expected)
    actual["dispatch"] = dict(projection_calls=4)
    actual.pop("w2")
    with pytest.raises(ValueError, match="Incomplete"):
        shared.compare_outputs(actual, expected)


def test_full_width_ordered_parity():
    data = shared.fixture()
    up = data["up"]
    codes = torch.stack((up[0][0, 0, :8] & 15, up[0][0, 0, :8] >> 4), dim=-1).flatten()
    assert set(codes.tolist()) == set(range(16))
    assert data["id"].startswith("nano-mxfp4-shared-")
    expected = shared.run_cpu_block(shared.ordered_project_cpu, data)
    actual = shared.run_cpu_block(fp_project, data)
    shared.compare_outputs(actual, expected)
    assert actual["w1"].shape == (data["tokens"] * 10, 4096)
    assert actual["w2"].shape == (data["tokens"] * 10, 768)
    assert actual["combined"].shape == (data["tokens"], 768)
    assert actual["dispatch"] == expected["dispatch"] == dict(projection_calls=4)


@pytest.mark.parametrize("name,change", [("w1", "up"), ("w2", "down")])
def test_changed_and_restored_routes(name, change):
    data = shared.fixture(tokens=2, experts=4, w1=(64, 64), w2=(64, 64), seed=17)
    raw, scale = data[change]
    x = data["x1"] if name == "w1" else data["x2"]
    repeat = 10 if name == "w1" else 1
    ids = torch.tensor(
        [[3, 0, 2, 1, 3, 0, 2, 1, 3, 0], [1, 2, 0, 3, 1, 2, 0, 3, 1, 2]],
        dtype=torch.int32,
    )

    def run(routes):
        routing = shared.align(routes, 4)
        ortho = torch.empty((20, 64), dtype=torch.bfloat16)
        shared.ordered_project_cpu(x, raw, scale, ortho, routes, routing, repeat)
        got = torch.empty_like(ortho)
        fp.reference(x, raw, scale, got, routing, repeat)
        assert torch.equal(got.view(torch.int16), ortho.view(torch.int16))
        return got

    original = run(ids)
    changed = run(ids.flip(1))
    restored = run(ids)
    assert not torch.equal(original, changed)
    assert torch.equal(original.view(torch.int16), restored.view(torch.int16))


def test_validation_and_boundary_scales():
    data = shared.fixture(tokens=1, experts=2, w1=(32, 32), w2=(32, 32), seed=19)
    raw, scale = data["up"]
    out = torch.empty((10, 32), dtype=torch.bfloat16)
    ids = torch.tensor([[1, 0, 1, 0, 1, 0, 1, 0, 1, 0]], dtype=torch.int32)
    routing = shared.align(ids, 2)
    x = data["x1"]
    fp.reference(x, raw, scale, out, routing, 10)
    with pytest.raises(ValueError, match="BF16 activation"):
        fp.reference(x.float(), raw, scale, out, routing, 10)
    with pytest.raises(ValueError, match="output rows"):
        fp.reference(x, raw, scale, out[:9], routing, 10)
    with pytest.raises(ValueError, match="routing"):
        fp.reference(x, raw, scale, out, (routing[0][:-1], routing[1], routing[2]), 10)
    with pytest.raises(ValueError, match="complete scale groups"):
        fp.decode_weights(torch.zeros((1, 15), dtype=torch.uint8), torch.zeros((1, 1), dtype=torch.uint8))
    with pytest.raises(ValueError, match="contiguous BF16 activation"):
        fp.reference(torch.zeros((1, 64), dtype=torch.bfloat16)[:, ::2], raw, scale, out, routing, 10)
    bad_end = (routing[0], routing[1], torch.tensor([15], dtype=torch.int32))
    with pytest.raises(ValueError, match="Invalid routing end"):
        fp.reference(x, raw, scale, out, bad_end, 10)
