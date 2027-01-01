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
        scheduler_config=Box(max_num_seqs=4 if four else 1, max_num_batched_tokens=512),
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
        widths = (17, 128, 384, 448, 504, 511, 512)
        for n in widths:
            assert ops._mix(range(3), range(n), None, release=not four) is fused.return_value
        assert original.call_count == 5 and fused.call_count == len(widths)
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
        "slots": (cfg.scheduler_config, "max_num_seqs", 2),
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


def segments():
    return [
        dict(
            device=0, address=100 * i, total_size=100, allocated_size=60, active_size=70, segment_pool_id=pool
        )
        for i, pool in enumerate([(0, 0), (1, 0), (2, 0), (1, 0), (0, 1)], 1)
    ]


def test_private_pools_do_not_double_count_graph_memory():
    data = segments()
    data.append(dict(data[0], device=1))
    result = study.allocator_bytes(data[::-1], 0, 300, 500, body=(1, 0), head=(2, 0))
    assert set(result) == {"default", "body", "head", "other"}
    assert result["body"] == dict(allocated=120, pending=20, inactive=60, reserved=200)
    assert result["head"] == result["default"] == result["other"]
    assert sum(r["reserved"] for r in result.values()) == 500
    shared = study.allocator_bytes(data, 0, 300, 500, body=(1, 0), head=(1, 0))
    assert shared["shared"] == shared["other"] == result["body"]
    assert set(shared) == {"default", "shared", "other"}
    assert study.allocator_bytes(data[:1], 0, 60, 100) == {"default": result["default"]}


@pytest.mark.parametrize(
    "change",
    [
        dict(total_size=90),
        dict(allocated_size=59),
        dict(allocated_size=-1),
        dict(active_size=59),
        dict(active_size=101),
        dict(address=201),
        dict(segment_pool_id=(False, 0)),
        dict(segment_pool_id=(0,)),
        dict(device=2),
    ],
)
def test_incomplete_or_inconsistent_snapshot(change):
    data = segments()
    data[2].update(change)
    with pytest.raises(ValueError):
        study.allocator_bytes(data, 0, 300, 500, body=(1, 0), head=(2, 0))


@pytest.mark.parametrize("head", [None, (0, 0), (3, 0), (-1, 0)])
def test_missing_or_invalid_head_pool(head):
    with pytest.raises(ValueError):
        study.allocator_bytes(segments(), 0, 300, 500, body=(1, 0), head=head)
