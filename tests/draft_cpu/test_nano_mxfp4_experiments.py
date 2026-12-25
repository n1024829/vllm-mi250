"""Opt-in M2.49 stream switch, layout and default-off contracts."""

from collections import Counter

import pytest
import torch

from vllm_cdna2.models.mistral5_nano import candidate
from vllm_cdna2.models.mistral5_nano.candidate import Ordered, mxfp4_layout, mxfp4_options


@pytest.fixture(autouse=True)
def clear_flags(monkeypatch):
    for name in (
        candidate.MXFP4_STREAM,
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


@pytest.mark.parametrize("stream,expected", [(None, False), ("0", False), ("1", True)])
def test_mxfp4_options_stream_only(monkeypatch, stream, expected):
    if stream is not None:
        monkeypatch.setenv(candidate.MXFP4_STREAM, stream)
    assert mxfp4_options() is expected
    assert candidate.expert_options() == (16, False)


@pytest.mark.parametrize("bad", ["", "true", "2", " 1"])
def test_mxfp4_options_reject_invalid(monkeypatch, bad):
    monkeypatch.setenv(candidate.MXFP4_STREAM, bad)
    with pytest.raises(ValueError, match=candidate.MXFP4_STREAM):
        mxfp4_options()
    with pytest.raises(ValueError, match=candidate.MXFP4_STREAM):
        mxfp4_layout((0, 0), None, 16, False)


def test_decode_coverage_and_subnormal_bit_logic():
    from scripts import nano_mxfp4_qualify as qualify

    raw = torch.arange(256, dtype=torch.uint8).reshape(2, 128)
    scales = torch.arange(256, dtype=torch.uint8).reshape(16, 16)
    assert qualify.decode_coverage(torch, raw, scales) == (16, 256)
    bits = torch.tensor([0x0000, 0x0001, 0x007F, 0x0080, 0x3F80, 0x7FC0, 0xBF80, 0x8001], dtype=torch.int32)
    decoded = bits.to(torch.int16).view(torch.bfloat16)
    assert qualify.subnormal_word_count(torch, decoded) == 3
    safe = torch.where(scales == 255, torch.tensor(127, dtype=torch.uint8), scales)
    assert int(safe[15, 15]) == 127 and int(safe[0, 0]) == 0


def test_changed_restored_checks_rotated_routes_then_restores(monkeypatch):
    from types import SimpleNamespace

    from scripts import nano_mxfp4_qualify as qualify

    data = SimpleNamespace(
        rows=1,
        ids=torch.arange(10, dtype=torch.int32).reshape(1, 10),
        gains=torch.ones((1, 10), dtype=torch.float32),
        x=torch.ones((1, 16), dtype=torch.bfloat16),
        scratch=(
            torch.empty((1, 16), dtype=torch.bfloat16),
            torch.empty((10, 8), dtype=torch.bfloat16),
            torch.empty((10, 8), dtype=torch.bfloat16),
            torch.empty((10, 16), dtype=torch.bfloat16),
        ),
        out=torch.empty((1, 16), dtype=torch.bfloat16),
    )
    original = data.ids.clone()
    rotated = torch.roll(original, 1, dims=1)
    calls = []

    def fake_run_once(torch, data, *, stream=False, expect=None):
        calls.append((data.ids.clone(), stream, expect))
        weight = torch.arange(1, data.ids.numel() + 1, dtype=torch.float32).reshape_as(data.ids)
        value = float((data.ids.to(torch.float32) * weight).sum()) % 97.0
        outputs = [torch.full_like(t, value) for t in (*data.scratch, data.out)]
        return outputs, dict(expect or {"tile16": 2})

    reference, _ = fake_run_once(torch, data, expect={"tile16": 2})
    calls.clear()
    monkeypatch.setattr(qualify, "run_once", fake_run_once)
    result = qualify.changed_restored(torch, data, reference, stream=True)
    assert result == {
        "changed_differs": True,
        "changed_exact": True,
        "restored_equal": True,
        "nonmutation": True,
        "dispatch": {
            "changed_off": {"tile16": 2},
            "changed_on": {"stream": 2},
            "restored_off": {"tile16": 2},
            "restored_on": {"stream": 2},
        },
    }
    assert len(calls) == 4
    assert torch.equal(calls[0][0], rotated) and torch.equal(calls[1][0], rotated)
    assert torch.equal(calls[2][0], original) and torch.equal(calls[3][0], original)
    assert [entry[1] for entry in calls] == [False, True, False, True]
    assert calls[0][2] == {"tile16": 2} and calls[1][2] == {"stream": 2}
    assert calls[2][2] == {"tile16": 2} and calls[3][2] == {"stream": 2}
    assert torch.equal(data.ids, original)

    def mutating_run_once(torch, data, *, stream=False, expect=None):
        data.ids.fill_(-1)
        return [t.clone() for t in (*data.scratch, data.out)], dict(expect or {"tile16": 2})

    monkeypatch.setattr(qualify, "run_once", mutating_run_once)
    with pytest.raises(ValueError, match="Route IDs mutated"):
        qualify.changed_restored(torch, data, reference, stream=True)


def test_fixture_generation_is_deterministic_and_device_consistent():
    from scripts import nano_mxfp4_qualify as qualify

    x, gains = qualify.fixture_tensors(torch, 3, 16, torch.device("cpu"))
    x2, gains2 = qualify.fixture_tensors(torch, 3, 16, torch.device("cpu"))
    assert x.shape == (3, 16) and gains.shape == (3, 10)
    assert x.dtype == torch.bfloat16 and gains.dtype == torch.float32
    assert torch.equal(x, x2) and torch.equal(gains, gains2)
    assert torch.allclose(gains.sum(1), torch.full((3,), 3.16))
    assert torch.all(gains[::2, 3] == 0)

    table = torch.zeros(1, dtype=torch.bfloat16)
    bank = (
        (torch.zeros((1, 8, 8), dtype=torch.uint8), torch.zeros((1, 8, 1), dtype=torch.uint8)),
        (torch.zeros((1, 16, 8), dtype=torch.uint8), torch.zeros((1, 16, 1), dtype=torch.uint8)),
        table,
    )
    first = qualify.fixture(torch, bank, 3)
    second = qualify.fixture(torch, bank, 3)
    assert first.ids.shape == (3, 10) and first.x.shape == (3, 16)
    assert first.gains.shape == (3, 10) and first.out.shape == (3, 16)
    assert first.scratch[1].shape == (30, 8) and first.scratch[3].shape == (30, 16)
    assert all(t.device.type == "cpu" for t in (*first.scratch, first.out, first.x, first.gains))
    assert torch.equal(first.x, second.x) and torch.equal(first.gains, second.gains)
    assert torch.equal(first.ids, second.ids)


def test_mxfp4_layout_defaults_and_conflicts(monkeypatch):
    assert mxfp4_layout((0, 0), None, 16, False) is False
    monkeypatch.setenv(candidate.MXFP4_STREAM, "1")
    assert mxfp4_layout((0, 0), None, 16, False) is True
    assert mxfp4_layout((0, 0), None, 16, False, fusion=(False, False)) is True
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
    monkeypatch.setenv(candidate.MXFP4_STREAM, "1")
    monkeypatch.setenv("VLLM_CDNA2_NANO_4K", "1")
    monkeypatch.setenv("VLLM_CDNA2_NANO_GRAPH_4K", "1")
    monkeypatch.setenv("VLLM_CDNA2_NANO_CONV_SILU", "1")
    with pytest.raises(ValueError, match="fusion"):
        mxfp4_layout((0, 0), None, 16, False)


def test_default_off_ordered_routes_keep_existing_contract():
    target = object.__new__(Ordered)
    target.expert_dispatch = Counter()
    target.expert_reuse = False
    ids = torch.arange(20, dtype=torch.int32).reshape(2, 10)
    assert target.expert_routes(ids) is None
    assert target.expert_dispatch == {}
    assert not hasattr(target, "expert_stream")
