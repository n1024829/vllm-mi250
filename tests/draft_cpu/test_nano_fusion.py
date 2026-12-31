"""Ordered GDP flag, fallback and bounded dispatch contracts without importing Triton."""

import sys
from types import SimpleNamespace as NS

import pytest
import torch

from vllm_cdna2.models.mistral5_nano.candidate import (
    FUSION_FLAGS,
    FusionDispatch,
    fusion_enabled,
    fusion_layout,
    fusion_options,
)
from vllm_cdna2.models.mistral5_nano.ordered_experiment import Tables
from vllm_cdna2.models.mistral5_nano.ordered_sigmoid import vector_silu

PACKAGE = "vllm_cdna2.models.mistral5_nano."


@pytest.mark.parametrize("name", FUSION_FLAGS)
def test_fusion_requires_graph_opt_in(monkeypatch, name):
    monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("VLLM_CDNA2_NANO_4K", raising=False)
    monkeypatch.delenv("VLLM_CDNA2_NANO_GRAPH_4K", raising=False)
    assert not fusion_enabled(name)
    for bad in ("", "yes", "true", " 1", "2"):
        monkeypatch.setenv(name, bad)
        with pytest.raises(ValueError, match="0 or 1"):
            fusion_enabled(name)
    monkeypatch.setenv(name, "1")
    with pytest.raises(ValueError, match="requires VLLM_CDNA2_NANO_4K=1"):
        fusion_enabled(name)
    monkeypatch.setenv("VLLM_CDNA2_NANO_4K", "1")
    with pytest.raises(ValueError, match="requires VLLM_CDNA2_NANO_GRAPH_4K=1"):
        fusion_enabled(name)
    monkeypatch.setenv("VLLM_CDNA2_NANO_GRAPH_4K", "1")
    assert fusion_enabled(name)
    monkeypatch.setenv(name, "0")
    assert not fusion_enabled(name)


def test_fusion_defaults_and_layout_contract(monkeypatch):
    for name in (*FUSION_FLAGS, "VLLM_CDNA2_NANO_4K", "VLLM_CDNA2_NANO_GRAPH_4K"):
        monkeypatch.delenv(name, raising=False)
    assert fusion_options() == (False, False)
    with pytest.raises(ValueError, match="Unknown"):
        fusion_enabled("VLLM_CDNA2_NANO_UNKNOWN")
    monkeypatch.setenv("VLLM_CDNA2_NANO_4K", "1")
    monkeypatch.setenv("VLLM_CDNA2_NANO_GRAPH_4K", "1")
    monkeypatch.setenv(FUSION_FLAGS[0], "1")
    assert fusion_options() == (True, False)
    for arguments in [
        ((0, 8), None, 16, False),
        ((32, 32), (16, 16), 16, False),
        ((0, 0), None, 8, False),
        ((0, 0), None, 32, False),
        ((0, 0), None, 16, True),
    ]:
        tiles, single, tile, reuse = arguments
        with pytest.raises(ValueError, match="layout"):
            fusion_layout((True, False), tiles, single, tile, reuse)
    fusion_layout((False, False), (0, 0), None, 16, False)
    fusion_layout((True, False), (0, 0), None, 16, False)


def test_ordered_history_and_fallback():
    rng = torch.Generator().manual_seed(211)
    stream = torch.randn(1020, 128, generator=rng).bfloat16()
    taps = torch.randn(128, 4, generator=rng).bfloat16()
    tables = Tables({"taps": taps}, convolution="vector")
    assert not hasattr(tables, "fusion")
    assert not hasattr(tables, "conv_count") and not hasattr(tables, "rms_count")
    past = stream[:3]
    start = 3
    for rows in (512, 504, 1):
        raw = stream[start : start + rows]
        mixed, history = tables._mix(past, raw, taps)
        terms = [stream[start - 3 + i : start - 3 + i + rows].float() * taps[:, i].float() for i in range(4)]
        z = sum(terms)
        assert torch.equal(mixed, vector_silu(z).bfloat16())
        assert not torch.equal(mixed, vector_silu(z.bfloat16().float()).bfloat16())
        start += rows
        assert torch.equal(history, stream[start - rows - 2 : start])
        past = history[-3:]
        assert torch.equal(past, stream[start - 3 : start])


def test_dispatch_exact_counts_nested_failure_and_replays(monkeypatch):
    calls = {"conv": 0, "rms": 0}

    def fake_conv(history, kernel):
        calls["conv"] += 1
        return history[3:].clone()

    def fake_rms(x, logits, table, weight):
        calls["rms"] += 1
        return x.clone()

    monkeypatch.setitem(sys.modules, PACKAGE + "ordered_fusion", NS(conv_silu=fake_conv, gated_rms=fake_rms))
    tables = Tables({"probe": torch.zeros(1)}, convolution="vector")
    dispatch = FusionDispatch(conv=True, rms=True)
    tables.fusion = dispatch
    conv = torch.zeros(3, 16896, dtype=torch.bfloat16)
    raw = torch.zeros(1, 16896, dtype=torch.bfloat16)
    kernel = torch.zeros(16896, 4, dtype=torch.bfloat16)
    x = torch.zeros(1, 24, 64, dtype=torch.bfloat16)
    logits = torch.zeros(1, 1536, dtype=torch.bfloat16)
    weight = torch.zeros(24, 64, dtype=torch.bfloat16)

    def body():
        out = None
        for _ in range(32):
            out, _ = tables._mix(conv, raw, kernel)
        for _ in range(32):
            out = tables._readout(x, logits, weight)
        return out

    dispatch.forward(body, capture=False)
    assert dispatch.receipt() == dict(
        conv=True,
        rms=True,
        expected={"conv": 32, "rms": 32},
        warmups=1,
        captures=0,
        replays=0,
        calls={"conv": 32, "rms": 32},
        active=False,
        failed=False,
    )
    assert calls == {"conv": 32, "rms": 32}
    dispatch.forward(body, capture=True)
    dispatch.note_replays(4)
    assert (dispatch.warmups, dispatch.captures, dispatch.replays) == (1, 1, 4)
    receipt = dispatch.receipt()
    receipt["calls"]["conv"] = 0
    assert dispatch.calls == {"conv": 32, "rms": 32}
    with pytest.raises(ValueError, match="Invalid"):
        dispatch.note_replays(-1)

    # Multi-row tables stay on the control path while the dispatch is inactive.
    before = dict(calls)
    multi = tables._mix(conv[:3], torch.zeros(2, 16896, dtype=torch.bfloat16), kernel)
    assert multi[0].shape == (2, 16896) and calls == before

    # A nested activation fails closed and poisons the dispatch permanently.
    failed = FusionDispatch(conv=True, rms=False)
    with pytest.raises(ValueError, match="Nested"):
        failed.forward(lambda: failed.forward(lambda: None, capture=False), capture=False)
    assert failed.failed and not failed.active
    assert failed.warmups == failed.captures == failed.replays == 0
    with pytest.raises(RuntimeError, match="failed"):
        failed.forward(lambda: None, capture=False)

    # Disabled kernels expect zero calls and stay on the control path.
    single = FusionDispatch(conv=True, rms=False)
    tables.fusion = single
    single.forward(lambda: [tables._mix(conv, raw, kernel) for _ in range(32)], capture=False)
    assert single.calls == {"conv": 32, "rms": 0}
    assert single.expected() == {"conv": 32, "rms": 0}
    multi_calls = dict(calls)
    multi_table = tables
    multi_dispatch = FusionDispatch(conv=True, rms=True)
    multi_table.fusion = multi_dispatch

    def multi_body():
        for _ in range(32):
            multi_table._mix(conv[:3], torch.zeros(2, 16896, dtype=torch.bfloat16), kernel)

    with pytest.raises(ValueError, match="Incomplete"):
        multi_dispatch.forward(multi_body, capture=False)
    assert calls == multi_calls and multi_dispatch.failed and not multi_dispatch.active

    # Short bodies fail the exact count gate without incrementing receipts.
    incomplete = FusionDispatch(conv=True, rms=False)
    with pytest.raises(ValueError, match="Incomplete"):
        incomplete.forward(lambda: None, capture=True)
    assert incomplete.failed and not incomplete.active
    assert incomplete.warmups == incomplete.captures == 0


def test_dispatch_reset_normalizes_warmed_receipt_and_fails_closed():
    dispatch = FusionDispatch(conv=True, rms=True)

    def body():
        for _ in range(32):
            dispatch.note("conv")
        for _ in range(32):
            dispatch.note("rms")

    dispatch.forward(body, capture=False)
    dispatch.forward(body, capture=True)
    dispatch.note_replays(5)
    assert dispatch.receipt() == dict(
        conv=True,
        rms=True,
        expected={"conv": 32, "rms": 32},
        warmups=1,
        captures=1,
        replays=5,
        calls={"conv": 32, "rms": 32},
        active=False,
        failed=False,
    )
    assert dispatch.reset() is dispatch
    assert dispatch.receipt() == dict(
        conv=True,
        rms=True,
        expected={"conv": 32, "rms": 32},
        warmups=0,
        captures=0,
        replays=0,
        calls={"conv": 0, "rms": 0},
        active=False,
        failed=False,
    )

    partial = FusionDispatch(conv=True, rms=False)
    partial.forward(lambda: [partial.note("conv") for _ in range(32)], capture=False)
    assert partial.receipt() == dict(
        conv=True,
        rms=False,
        expected={"conv": 32, "rms": 0},
        warmups=1,
        captures=0,
        replays=0,
        calls={"conv": 32, "rms": 0},
        active=False,
        failed=False,
    )
    assert partial.reset() is partial
    assert partial.receipt() == dict(
        conv=True,
        rms=False,
        expected={"conv": 32, "rms": 0},
        warmups=0,
        captures=0,
        replays=0,
        calls={"conv": 0, "rms": 0},
        active=False,
        failed=False,
    )

    capture_only = FusionDispatch(conv=True, rms=False)
    capture_only.forward(lambda: [capture_only.note("conv") for _ in range(32)], capture=True)
    with pytest.raises(ValueError, match="warmup/capture"):
        capture_only.reset()

    partial_replays = FusionDispatch(conv=True, rms=False)
    partial_replays.forward(lambda: [partial_replays.note("conv") for _ in range(32)], capture=False)
    partial_replays.note_replays(1)
    with pytest.raises(ValueError, match="replay"):
        partial_replays.reset()

    warmups = FusionDispatch(conv=True, rms=False)
    warmups.forward(lambda: [warmups.note("conv") for _ in range(32)], capture=False)
    warmups.forward(lambda: [warmups.note("conv") for _ in range(32)], capture=True)
    assert warmups.reset() is warmups
    assert warmups.receipt() == dict(
        conv=True,
        rms=False,
        expected={"conv": 32, "rms": 0},
        warmups=0,
        captures=0,
        replays=0,
        calls={"conv": 0, "rms": 0},
        active=False,
        failed=False,
    )

    active = FusionDispatch(conv=True, rms=False)
    with pytest.raises(RuntimeError, match="active"):
        active.forward(lambda: active.reset(), capture=False)
    assert active.failed and not active.active
    with pytest.raises(RuntimeError, match="failed"):
        active.reset()

    failed = FusionDispatch(conv=True, rms=False)
    with pytest.raises(ValueError, match="Incomplete"):
        failed.forward(lambda: None, capture=False)
    with pytest.raises(RuntimeError, match="failed"):
        failed.reset()
