"""Opt-in M2.49/M2.59 switch, layout and route contracts."""

from collections import Counter
from types import SimpleNamespace as NS

import pytest
import torch

from vllm_cdna2.models.mistral5_nano import candidate
from vllm_cdna2.models.mistral5_nano.candidate import Ordered, mxfp4_layout, mxfp4_options


@pytest.fixture(autouse=True)
def clear_flags(monkeypatch):
    for name in (
        candidate.MXFP4_STREAM,
        candidate.MXFP4_GROUP,
        "VLLM_CDNA2_NANO_EXPERT_TILE",
        "VLLM_CDNA2_NANO_EXPERT_REUSE",
        "VLLM_CDNA2_NANO_PETIT_W1",
        "VLLM_CDNA2_NANO_PETIT_W2",
        "VLLM_CDNA2_NANO_SINGLE",
        "VLLM_CDNA2_NANO_MXFP4_FP16",
        "VLLM_CDNA2_NANO_MXFP4_INT8",
        "VLLM_CDNA2_NANO_4K",
        "VLLM_CDNA2_NANO_GRAPH_4K",
        "VLLM_CDNA2_NANO_CONV_SILU",
        "VLLM_CDNA2_NANO_GATED_RMS",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize(
    "stream,group,expected",
    [
        (None, None, (False, False)),
        ("0", "0", (False, False)),
        ("1", None, (True, False)),
        (None, "1", (False, True)),
        ("1", "1", (True, True)),
    ],
)
def test_mxfp4_options_independent(monkeypatch, stream, group, expected):
    if stream is not None:
        monkeypatch.setenv(candidate.MXFP4_STREAM, stream)
    if group is not None:
        monkeypatch.setenv(candidate.MXFP4_GROUP, group)
    assert mxfp4_options() == expected
    assert candidate.expert_options() == (16, False)


@pytest.mark.parametrize(
    "name,bad",
    [
        (candidate.MXFP4_STREAM, ""),
        (candidate.MXFP4_STREAM, "true"),
        (candidate.MXFP4_STREAM, "2"),
        (candidate.MXFP4_STREAM, " 1"),
        (candidate.MXFP4_GROUP, ""),
        (candidate.MXFP4_GROUP, "yes"),
        (candidate.MXFP4_GROUP, "2"),
    ],
)
def test_mxfp4_options_reject_invalid(monkeypatch, name, bad):
    monkeypatch.setenv(name, bad)
    with pytest.raises(ValueError, match=name):
        mxfp4_options()
    with pytest.raises(ValueError, match=name):
        mxfp4_layout((0, 0), None, 16, False)


def test_mxfp4_layout_defaults_and_conflicts(monkeypatch):
    assert mxfp4_layout((0, 0), None, 16, False) == (False, False)
    monkeypatch.setenv(candidate.MXFP4_STREAM, "1")
    assert mxfp4_layout((0, 0), None, 16, False) == (True, False)
    monkeypatch.setenv(candidate.MXFP4_GROUP, "1")
    assert mxfp4_layout((0, 0), None, 16, False) == (True, True)
    assert mxfp4_layout((0, 0), None, 16, False, fusion=(False, False)) == (True, True)
    for tiles, single, tile, reuse, fusion, match in [
        ((8, 0), None, 16, False, None, "Petit"),
        ((0, 0), (32, 8), 16, False, None, "Petit"),
        ((0, 0), None, 8, False, None, "expert layout"),
        ((0, 0), None, 32, False, None, "expert layout"),
        ((0, 0), None, 16, True, None, "expert layout"),
        ((0, 0), None, 16, False, (True, False), "fusion"),
    ]:
        with pytest.raises(ValueError, match=match):
            mxfp4_layout(tiles, single, tile, reuse, fusion=fusion)
    monkeypatch.setenv("VLLM_CDNA2_NANO_MXFP4_FP16", "1")
    with pytest.raises(ValueError, match="MXFP4_FP16"):
        mxfp4_layout((0, 0), None, 16, False, fusion=(False, False))
    monkeypatch.setenv("VLLM_CDNA2_NANO_MXFP4_FP16", "0")
    monkeypatch.setenv("VLLM_CDNA2_NANO_MXFP4_INT8", "1")
    with pytest.raises(ValueError, match="MXFP4_INT8"):
        mxfp4_layout((0, 0), None, 16, False, fusion=(False, False))
    monkeypatch.setenv("VLLM_CDNA2_NANO_MXFP4_INT8", "1")
    monkeypatch.setenv("VLLM_CDNA2_NANO_MXFP4_FP16", "1")
    with pytest.raises(ValueError, match="exclusive"):
        mxfp4_layout((0, 0), None, 16, False, fusion=(False, False))


def test_mxfp4_layout_reads_fusion_env(monkeypatch):
    monkeypatch.setenv(candidate.MXFP4_GROUP, "1")
    monkeypatch.setenv("VLLM_CDNA2_NANO_4K", "1")
    monkeypatch.setenv("VLLM_CDNA2_NANO_GRAPH_4K", "1")
    monkeypatch.setenv("VLLM_CDNA2_NANO_CONV_SILU", "1")
    with pytest.raises(ValueError, match="fusion"):
        mxfp4_layout((0, 0), None, 16, False)


@pytest.mark.parametrize(
    "env,error",
    [
        ({"VLLM_CDNA2_NANO_MXFP4_STREAM": "1", "VLLM_CDNA2_NANO_EXPERT_REUSE": "1"}, "expert layout"),
        ({"VLLM_CDNA2_NANO_MXFP4_GROUP": "1", "VLLM_CDNA2_NANO_PETIT_W1": "8"}, "Petit"),
        ({"VLLM_CDNA2_NANO_MXFP4_GROUP": "1", "VLLM_CDNA2_NANO_SINGLE": "32/8"}, "Petit"),
        ({"VLLM_CDNA2_NANO_MXFP4_STREAM": "1", "VLLM_CDNA2_NANO_EXPERT_TILE": "8"}, "expert layout"),
        ({"VLLM_CDNA2_NANO_MXFP4_STREAM": "1", "VLLM_CDNA2_NANO_MXFP4_FP16": "1"}, "FP16"),
        (
            {
                "VLLM_CDNA2_NANO_MXFP4_GROUP": "1",
                "VLLM_CDNA2_NANO_4K": "1",
                "VLLM_CDNA2_NANO_GRAPH_4K": "1",
                "VLLM_CDNA2_NANO_GATED_RMS": "1",
            },
            "fusion",
        ),
    ],
)
def test_ordered_rejects_new_flag_conflicts_before_tables(monkeypatch, env, error):
    monkeypatch.setattr(torch.backends.cpu, "get_cpu_capability", lambda: "AVX2")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    tiles = (
        (8, 0)
        if env.get("VLLM_CDNA2_NANO_PETIT_W1")
        else (32, 32)
        if env.get("VLLM_CDNA2_NANO_SINGLE")
        else (0, 0)
    )
    bank = NS(draft=False, tp=1, tiles=tiles, values={}, device="cpu")
    with pytest.raises(ValueError, match=error):
        candidate.Ordered(bank, prefill=False)


@pytest.mark.parametrize("rows", [1, 2, 3, 4, 17, 32, 504, 512])
@pytest.mark.parametrize("pattern", ["recorded", "skewed", "disjoint"])
def test_group_route_sorting_and_default_off(rows, pattern):
    target = object.__new__(Ordered)
    target.expert_dispatch = Counter()
    target.expert_reuse = False
    ids = _route_ids(rows, pattern)
    assert target.expert_routes(ids) is None
    assert target.expert_dispatch == {}
    assert not hasattr(target, "expert_groups")
    target.expert_groups = True
    for _ in range(2):
        routes = target.expert_routes(ids)
        if rows == 1:
            assert routes is None and target.expert_dispatch == {}
            continue
        owners, slots = routes
        assert owners.dtype == torch.int32 and slots.dtype == torch.int64
        assert torch.equal(owners, ids.flatten()[slots])
        assert torch.equal(slots.sort().values, torch.arange(ids.numel()))
        assert (owners[1:] >= owners[:-1]).all()
        expected_values, expected_slots = torch.sort(ids.flatten(), stable=True)
        assert torch.equal(owners, expected_values) and torch.equal(slots, expected_slots)
    assert target.expert_dispatch == ({"sort": 2} if rows > 1 else {})


def _route_ids(rows, pattern):
    ten = torch.arange(10, dtype=torch.int32)
    if pattern == "recorded":
        return torch.stack([ten.roll(i) for i in range(rows)])
    if pattern == "skewed":
        return torch.stack([torch.cat((ten[:5], 5 + (ten[5:] + 5 * i) % 165)) for i in range(rows)])
    if pattern == "disjoint":
        return torch.arange(rows * 10, dtype=torch.int32).reshape(rows, 10) * 17 % 170
    raise ValueError(pattern)
