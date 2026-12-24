"""Rehearse the M1.1 qualification driver without starting an engine."""

import os

import pytest

from scripts import mini_qualification as qualification
from vllm_cdna2.io import append, save


@pytest.mark.parametrize("index,expected", [(0, [None, "A"]), (1, ["A", None])])
def test_fusion_pair(tmp_path, monkeypatch, index, expected):
    for flag in ("VLLM_CDNA2_DSPARK_FUSION", "VLLM_CDNA2_FUSION"):
        monkeypatch.delenv(flag, raising=False)
    monkeypatch.setenv("VLLM_CDNA2_PROFILE", "default")
    save(tmp_path / "eager" / f"dspark-{index}" / "trial.json", {"method": "dspark"})
    order = []

    def measure(trial, path, engine, blocks, smoke):
        variant = os.getenv("VLLM_CDNA2_DSPARK_FUSION")
        assert variant == trial["mini_fusion"] and engine == index and not smoke
        order.append(variant)
        worker = dict(mini_fusion=variant, dspark_fusion=variant, fusion_enabled=bool(variant))
        save(path / "worker-0.json", worker)
        for i in range(-3, blocks):
            append(path / ("warmups.jsonl" if i < 0 else "requests.jsonl"), {"tpot_s": 1 / (10 + i)})
        counters = dict(steps=1, proposed=7, accepted=7, verified=7, **{f"pos{i}": 1 for i in range(7)})
        return dict(recovery=[1, 2], counters=counters)

    monkeypatch.setattr(qualification.spec_bench, "measure", measure)
    monkeypatch.setattr(
        qualification.spec_bench, "compare", lambda a, b: {"greedy_parity": bool(a and a == b)}
    )
    result = qualification.fusion_pair(tmp_path, index)
    assert order == expected and list(result) == [arm or "control" for arm in expected]
    assert result["A"] == result["control"] == dict(median=12, minimum=10, maximum=14)
    assert not os.getenv("VLLM_CDNA2_DSPARK_FUSION") and not os.getenv("VLLM_CDNA2_FUSION")


def test_failure_restores_environment(monkeypatch, tmp_path):
    monkeypatch.delenv("VLLM_CDNA2_FUSION", raising=False)
    monkeypatch.delenv("VLLM_CDNA2_DSPARK_FUSION", raising=False)
    monkeypatch.setenv("VLLM_CDNA2_PROFILE", "default")
    save(tmp_path / "eager/dspark-1/trial.json", {})

    def fail(*args):
        assert os.getenv("VLLM_CDNA2_DSPARK_FUSION") == "A"
        raise ValueError("Dispatch failure")

    monkeypatch.setattr(qualification.spec_bench, "measure", fail)
    with pytest.raises(ValueError, match="Dispatch failure"):
        qualification.fusion_pair(tmp_path, 1)
    assert not os.getenv("VLLM_CDNA2_DSPARK_FUSION") and not os.getenv("VLLM_CDNA2_FUSION")
