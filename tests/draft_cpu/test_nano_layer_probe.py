"""One-layer change inventory and calibration controls."""

from collections import Counter

import pytest
import torch

from scripts import nano_layer_probe as probe
from vllm_cdna2.models.mistral5_nano.layout import layers, schema


def test_plan():
    scaled = [key.removesuffix(".qscale_weight") for key, _ in schema() if key.endswith(".qscale_weight")]
    experts = [f"layers.{i}.experts.w{part}" for i, _, moe in layers() if moe for part in (1, 2)]
    trials = list(probe.plan(scaled + experts))
    assert len(set(trials)) == len(trials) == 312
    assert Counter(t for t, _ in trials) == dict(matrix=96, estimate=56, operand=160)
    assert set(name for kind, name in trials if kind == "estimate") == set(experts)
    assert {name for kind, name in trials if kind == "matrix"} == {
        f"layers.{i}.attention.w{part}" for i, k, _ in layers() if k == "M" for part in "qkv"
    }


def test_rescue():
    raw = torch.tensor([[8, -7, 6], [0, 0, 0]], dtype=torch.bfloat16)
    mx = torch.zeros_like(raw)
    result, mask = probe.rescue(raw, mx)
    assert result.tolist() == [[8, -7, 0], [0, 0, 0]]
    assert mask.sum() == 2
    assert not mx.count_nonzero() and raw[0, 2] == 6
    with pytest.raises(ValueError):
        probe.rescue(raw.float(), mx)


def test_local_metrics():
    rows = [[4, 2, 3, 0.5, 0, 0, 3, 0.5] for _ in range(4)]
    assert probe.local_metrics("estimate", "w1", rows, {}) == (16, 8, 12)
    rows[0][4] = 1
    with pytest.raises(ValueError, match="Ordered"):
        probe.local_metrics("estimate", "w1", rows, {})
    profile = {f"{i}/w2": [[4, 2, 0, 0], [3, 1, 5, 1], [3, 1, 5, 1], [4, 2, 0, 0]] for i in (0, 4, 5)}
    local = [[1, 3, 7, 10, 5, 5]]
    assert probe.local_metrics("operand", "w2", local, profile) == (10, 5, 15)
    profile["4/w2"][3][2] = 1
    with pytest.raises(ValueError, match="Unstable"):
        probe.local_metrics("operand", "w2", local, profile)
    with pytest.raises(ValueError, match="Invalid"):
        probe.local_metrics("matrix", "wq", [[1, 2, 0, float("nan")]] * 5, {})
