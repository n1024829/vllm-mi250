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


def test_tap():
    calls = []

    def record(fn, *args, **kwargs):
        calls.append(args)
        return fn(*args, **kwargs)

    assert probe.Tap({(1,): pow}, record)[(1,)](2, 3) == 8
    assert calls == [(2, 3)]
