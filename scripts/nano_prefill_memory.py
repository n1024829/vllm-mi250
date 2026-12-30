"""Measure Nano convolution scratch in an isolated ordered worker with the original cache layout."""

from contextlib import contextmanager
from unittest.mock import patch


def _fused(conv, raw, kernel):
    import torch

    from vllm_cdna2.models.mistral5_nano.ordered_fusion import conv_silu

    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Unexpected capture during Nano prefill")
    history = torch.cat((conv, raw))
    return conv_silu(history, kernel), history[1:]


@contextmanager
def prefill(target, engine):
    """Reuse the vector kernel on long windows. Preserve every history row."""
    graph = target.decode_graph
    bank = target.model
    ops = getattr(bank, "ordered", None)
    cfg = engine.vllm_config
    if (
        graph is None
        or graph.failed
        or graph.pending_head
        or target.draft
        or target.tp != 1
        or target.context_limit != 4096
        or bank.tp != 1
        or not bank.serial_projections
        or cfg.num_speculative_tokens
        or cfg.cache_config.enable_prefix_caching
        or getattr(cfg, "kv_transfer_config", None) is not None
        or cfg.scheduler_config.max_num_batched_tokens != 512
        or cfg.scheduler_config.max_num_seqs != (4 if graph.four else 1)
        or ops is None
        or ops.convolution != "vector"
        or getattr(ops, "fusion", None) is not None
        or getattr(ops, "experiments", None) is not None
        or ops.prefill != target.prefill
        or target.prefill == graph.four
        or ops.prefill_kernel != ("off" if graph.four else "wide16_expert128_qkv")
        or engine.has_unfinished_requests()
    ):
        raise ValueError("Expected an idle Nano target on the single or four-request 4K graph")

    original = ops._mix

    def mix(conv, raw, kernel, *, release=False):
        if len(raw) <= 16:
            return original(conv, raw, kernel, release=release)
        if len(raw) > 512 or len(conv) != 3 or release is not target.prefill:
            raise ValueError("Unexpected Nano prefill window")
        return _fused(conv, raw, kernel)

    with patch.object(ops, "_mix", mix):
        yield
    if (
        graph is not target.decode_graph
        or graph.failed
        or graph.pending_head
        or engine.has_unfinished_requests()
    ):
        raise RuntimeError("Incomplete Nano memory trial")


def allocator_bytes(segments, device, allocated, reserved, *, body=None, head=None):
    """Split a synchronized allocator snapshot without publishing device addresses."""

    def pool_id(value):
        if not isinstance(value, tuple) or len(value) != 2 or any(type(i) is not int or i < 0 for i in value):
            raise ValueError("Invalid memory pool")
        return value

    def counts(live, active, total):
        if not all(type(v) is int for v in (live, active, total)) or not 0 <= live <= active <= total:
            raise ValueError("Invalid memory counters")
        return dict(allocated=live, pending=active - live, inactive=total - active, reserved=total)

    owners = {(0, 0): "default"}
    if body is not None or head is not None:
        if (0, 0) in (pool_id(body), pool_id(head)):
            raise ValueError("Graph assigned to default pool")
        if body == head:
            owners[body] = "shared"
        else:
            owners[body], owners[head] = "body", "head"

    groups = {}
    end = 0
    for s in sorted(segments, key=lambda x: x["address"]):
        if s["device"] != device:
            continue
        start = s["address"]
        if type(start) is not int or start < end or start <= 0 or s["total_size"] <= 0:
            raise ValueError("Invalid or overlapping allocator segments")
        end = start + s["total_size"]
        group = owners.get(pool_id(s["segment_pool_id"]), "other")
        subtotal = groups.setdefault(group, counts(0, 0, 0))
        for field, size in counts(s["allocated_size"], s["active_size"], s["total_size"]).items():
            subtotal[field] += size
    if not groups or any(label not in groups for label in owners.values()):
        raise ValueError("Missing memory pool")
    for field, value in (("allocated", allocated), ("reserved", reserved)):
        if sum(row[field] for row in groups.values()) != value:
            raise ValueError("Allocator counters disagree with snapshot")
    return groups
