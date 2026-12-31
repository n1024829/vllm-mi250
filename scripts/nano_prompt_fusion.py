"""Diagnostic only. Apply ordered GDP fusions to one cleared short prompt in an isolated worker."""

from contextlib import contextmanager
from unittest.mock import patch


def _kernels():
    from vllm_cdna2.models.mistral5_nano.ordered_fusion import conv_silu, gated_rms

    return conv_silu, gated_rms


@contextmanager
def prompt(target, engine, rows):
    """Keep single rows, including graph capture and the independent audit, on their original path."""
    import torch

    graph = target.decode_graph
    bank = target.model
    ops = bank.ordered
    dispatch = getattr(ops, "fusion", None)
    config = engine.vllm_config
    if (
        type(rows) is not int
        or rows not in (6, 7)
        or target.tp != 1
        or target.context_limit != 4096
        or not target.prefill
        or graph is None
        or graph.four
        or graph.failed
        or bank.tp != 1
        or not bank.serial_projections
        or getattr(bank, "batch_mtp_gdp", False)
        or dispatch is None
        or dispatch.active
        or dispatch.failed
        or not (dispatch.conv and dispatch.rms)
        or ops.convolution != "vector"
        or config.num_speculative_tokens
        or config.cache_config.enable_prefix_caching
        or config.scheduler_config.max_num_seqs != 2
        or config.scheduler_config.max_num_batched_tokens != 512
        or engine.has_unfinished_requests()
    ):
        raise ValueError("Expected one cleared short Nano prompt with ordered graph fusions")

    conv_silu, gated_rms = _kernels()
    mix, readout = ops._mix, ops._readout
    widths = (rows - 3, 3) * 32
    completed = 0
    pending = False

    def convolution(conv, raw, kernel, *, release=False):
        nonlocal pending
        if len(raw) == 1:
            return mix(conv, raw, kernel, release=release)
        if (
            release
            or pending
            or dispatch.active
            or completed >= len(widths)
            or len(raw) != widths[completed]
            or len(conv) != 3
        ):
            raise ValueError("Unexpected Nano convolution window")
        history = torch.cat((conv, raw))
        mixed = conv_silu(history, kernel)
        pending = True
        return mixed, history[1:]

    def normalize(outputs, logits, weight):
        nonlocal completed, pending
        if len(logits) == 1:
            return readout(outputs, logits, weight)
        if not pending or dispatch.active or len(outputs) != len(logits) or len(logits) != widths[completed]:
            raise ValueError("Unexpected Nano readout window")
        result = gated_rms(torch.stack(outputs), logits, ops.gate, weight)
        pending = False
        completed += 1
        return result

    with patch.object(ops, "_mix", convolution), patch.object(ops, "_readout", normalize):
        yield
    if (
        pending
        or completed != len(widths)
        or graph is not target.decode_graph
        or graph.failed
        or dispatch.failed
    ):
        raise RuntimeError("Incomplete fused Nano prompt or changed graph")
