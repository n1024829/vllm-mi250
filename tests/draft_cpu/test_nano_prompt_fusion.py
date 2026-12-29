"""Exercise both short prompts without importing any GPU kernels."""

from types import SimpleNamespace as Box

import pytest
import torch

from scripts import nano_prompt_fusion as trial
from vllm_cdna2.models.mistral5_nano.candidate import FusionDispatch


@pytest.fixture
def worker(monkeypatch):
    ops = Box(
        convolution="vector",
        fusion=FusionDispatch(conv=True, rms=True),
        gate=object(),
        _mix=lambda *args, **kw: ("original", kw["release"]),
        _readout=lambda *args: "original",
    )
    bank = Box(tp=1, serial_projections=True, ordered=ops)
    target = Box(
        model=bank, tp=1, context_limit=4096, prefill=True, decode_graph=Box(four=False, failed=False)
    )
    config = Box(
        cache_config=Box(enable_prefix_caching=False),
        num_speculative_tokens=0,
        scheduler_config=Box(max_num_seqs=2, max_num_batched_tokens=512),
    )
    engine = Box(vllm_config=config, has_unfinished_requests=lambda: False)
    calls = []

    def conv(history, kernel):
        assert kernel == "taps"
        calls.append(("conv", len(history) - 3))
        return history[3:] + 1

    def rms(outputs, logits, gate, weight):
        assert gate is ops.gate and weight == "scale"
        calls.append(("rms", len(logits)))
        return outputs + logits

    monkeypatch.setattr(trial, "_kernels", lambda: (conv, rms))
    return target, engine, ops, calls


@pytest.mark.parametrize("size", [6, 7])
def test_two_windows(worker, size):
    target, engine, ops, calls = worker
    mix, readout = ops._mix, ops._readout
    sequence = torch.arange(3 + size)
    with trial.prompt(target, engine, size):
        for _ in range(32):
            past = sequence[:3]
            for x in sequence[3:].split([size - 3, 3]):
                y, history = ops._mix(past, x, "taps")
                assert torch.equal(history, torch.cat((past[1:], x)))
                assert torch.equal(y, x + 1)
                z = ops._readout(list(y), x, "scale")
                assert torch.equal(z, x + y)
                past = history[-3:]
                assert ops._mix(past, x[:1], None) == ("original", False)
                assert ops._readout([], x[:1], None) == "original"
            assert torch.equal(past, sequence[-3:])
    assert ops._mix is mix and ops._readout is readout
    assert calls == [("conv", size - 3), ("rms", size - 3), ("conv", 3), ("rms", 3)] * 32


@pytest.mark.parametrize("fault", ["tp", "mtp", "prefix", "busy", "width", "graph", "arithmetic", "disabled"])
def test_profile(worker, fault):
    target, engine, ops, calls = worker
    if fault == "tp":
        target.tp = 2
    if fault == "mtp":
        engine.vllm_config.num_speculative_tokens = 1
    if fault == "prefix":
        engine.vllm_config.cache_config.enable_prefix_caching = True
    if fault == "busy":
        engine.has_unfinished_requests = lambda: True
    if fault == "graph":
        target.decode_graph.four = True
    if fault == "arithmetic":
        ops.convolution = "native"
    if fault == "disabled":
        ops.fusion = FusionDispatch(conv=True, rms=False)
    with (
        pytest.raises(ValueError, match="cleared"),
        trial.prompt(target, engine, 8 if fault == "width" else 6),
    ):
        pytest.fail("admitted an unsupported workload")
    assert not calls


@pytest.mark.parametrize(
    "fault", ["empty", "wrong", "release", "missing", "double", "order", "width", "error"]
)
def test_restore_after_failure(worker, fault):
    target, engine, ops, _ = worker
    mix, readout = ops._mix, ops._readout
    x = torch.arange(3)
    error = RuntimeError if fault in ("empty", "missing", "error") else ValueError
    with pytest.raises(error), trial.prompt(target, engine, 6):
        if fault == "order":
            ops._readout(list(x), x, "scale")
        if fault != "empty":
            ops._mix(x, x[:2] if fault == "wrong" else x, "taps", release=fault == "release")
        if fault == "double":
            ops._mix(x, x, "taps")
        if fault == "width":
            ops._readout(list(x), x[:2], "scale")
        if fault == "error":
            raise RuntimeError("worker failed")
    assert ops._mix is mix and ops._readout is readout
