"""Bound the isolated convolution change to the tested prompt windows."""

from types import SimpleNamespace as Box
from unittest.mock import Mock

import pytest

from scripts import nano_prefill_memory as study


def build(four):
    ops = Box(
        convolution="vector",
        prefill=not four,
        prefill_kernel="off" if four else "wide16_expert128_qkv",
        _mix=Mock(),
    )
    target = Box(
        decode_graph=Box(four=four, failed=False, pending_head=False),
        model=Box(ordered=ops, tp=1, serial_projections=True),
        context_limit=4096,
        tp=1,
        draft=False,
        prefill=not four,
    )
    config = Box(
        cache_config=Box(enable_prefix_caching=False),
        scheduler_config=Box(max_num_seqs=4 if four else 2, max_num_batched_tokens=512),
        num_speculative_tokens=0,
    )
    return target, Box(vllm_config=config, has_unfinished_requests=lambda: False)


@pytest.mark.parametrize("four", [False, True])
def test_window_selection_and_restoration(monkeypatch, four):
    target, engine = build(four)
    ops = target.model.ordered
    original = ops._mix
    fused = Mock()
    monkeypatch.setattr(study, "_fused", fused)
    with study.prefill(target, engine):
        for n in (1, 2, 3, 4, 16):
            assert ops._mix(range(3), range(n), None) is original.return_value
        for n in (17, 128, 448, 504, 511, 512):
            assert ops._mix(range(3), range(n), None, release=not four) is fused.return_value
        assert original.call_count == 5 and fused.call_count == 6
        for h, n, release in ((2, 17, not four), (3, 513, not four), (3, 128, four)):
            with pytest.raises(ValueError, match="window"):
                ops._mix(range(h), range(n), None, release=release)
    assert ops._mix is original


@pytest.mark.parametrize("four", [False, True])
@pytest.mark.parametrize("fault", ["tp", "capture", "partial", "draft", "history", "spec", "slots", "prefix"])
def test_worker_guard(four, fault):
    target, engine = build(four)
    ops, cfg = target.model.ordered, engine.vllm_config
    owner, key, value = {
        "tp": (target, "tp", 2),
        "capture": (target.decode_graph, "pending_head", True),
        "partial": (ops, "fusion", object()),
        "draft": (target, "draft", True),
        "history": (ops, "prefill_kernel", "unknown"),
        "spec": (cfg, "num_speculative_tokens", 1),
        "slots": (cfg.scheduler_config, "max_num_seqs", 3),
        "prefix": (cfg.cache_config, "enable_prefix_caching", True),
    }[fault]
    setattr(owner, key, value)
    with pytest.raises(ValueError, match="idle Nano"), study.prefill(target, engine):
        pytest.fail("Admitted incompatible worker")


def test_failed_window_restores_dispatch(monkeypatch):
    target, engine = build(False)
    ops = target.model.ordered
    original = ops._mix
    monkeypatch.setattr(study, "_fused", Mock(side_effect=RuntimeError("kernel")))
    with pytest.raises(RuntimeError, match="kernel"), study.prefill(target, engine):
        ops._mix(range(3), range(512), None, release=True)
    assert ops._mix is original
    with pytest.raises(RuntimeError, match="Incomplete"), study.prefill(target, engine):
        target.decode_graph.failed = True
    assert ops._mix is original
