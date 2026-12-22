import pytest
import torch

from vllm_cdna2.models.inkling2_mini.drift import rounding


def test_probability_rounding_on_matching_history():
    rng = torch.Generator().manual_seed(42)
    data = {}
    for name, width in {
        "q": 3072,
        "key": 144 * 8 * 128,
        "value": 144 * 8 * 128,
        "gate": 3072,
        "sinks": 24,
        "relative_bias": 24 * 144,
        "gated_output": 3072,
    }.items():
        x = torch.randn(1, width, generator=rng).bfloat16()
        data[name] = {"decode": x, "teacher": x.clone()}

    report = rounding(torch, data, 2)
    assert report["matched_inputs"] and report["predicted"] > 0
    assert report["fp64_max"] < 1e-12
    assert report["observed"] == report["overlap"] == report["exact_endpoints"] == 0
    for side in ("decode", "teacher"):
        data["relative_bias"][side].zero_()
        data["q"][side].zero_()
    assert rounding(torch, data, 2)["predicted"] == 0
    data["q"]["teacher"][0, 0] = 1
    assert rounding(torch, data, 2) == {"matched_inputs": False}
    data["q"]["teacher"][0, 0] = torch.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        rounding(torch, data, 2)
