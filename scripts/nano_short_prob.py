# Exponential coefficients from SLEEF, Copyright Naoki Shibata and contributors 2010 - 2025.
# Distributed under the Boost Software License 1.0, see LICENSE-SLEEF.txt.
"""Opt-in single-wave masked softmax for ordered Nano attention."""

import torch
import triton
import triton.language as tl

from vllm_cdna2.models.mistral5_nano.ordered_device import OPTS
from vllm_cdna2.models.mistral5_nano.ordered_sigmoid import _HIGH, _LOW, _POLY


@triton.jit
def _exp(x, HIGH: tl.constexpr, LOW: tl.constexpr, POLY: tl.constexpr):
    # x <= 0. Clip before integer conversion, including subtraction overflow.
    z = tl.maximum(x, -104.0)
    # FP32 round-to-nearest-even over [-151, 0] using unit spacing in [2^23, 2^24).
    n = (z * 1.4426950408889634 - 12582912.0) + 12582912.0
    k = n.to(tl.float64)
    residual = (z.to(tl.float64) - k * HIGH).to(tl.float32)
    residual = (residual.to(tl.float64) - k * LOW).to(tl.float32)
    r = residual.to(tl.float64)
    p = tl.full(x.shape, POLY[0], tl.float32)
    for j in tl.static_range(1, 6):
        p = (p.to(tl.float64) * r + POLY[j]).to(tl.float32)
    square = (residual * residual).to(tl.float64)
    mantissa = 1.0 + (r + square * p.to(tl.float64)).to(tl.float32)
    first = tl.maximum(n.to(tl.int32), -126)
    second = n.to(tl.int32) - first
    e = mantissa * ((second + 127) << 23).to(tl.float32, bitcast=True)
    e = e * ((first + 127) << 23).to(tl.float32, bitcast=True)
    # A live NaN (including inf - inf) must still poison the row.
    return tl.where(x != x, x, tl.where(x < -104.0, 0.0, e))


@triton.jit
def _eight(x, ROWS: tl.constexpr):
    even, odd = tl.split(tl.reshape(x, (ROWS, 2, 2, 2)))
    ae, cg = tl.split(even)
    bf, dh = tl.split(odd)
    a, e = tl.split(ae)
    b, f = tl.split(bf)
    c, g = tl.split(cg)
    d, h = tl.split(dh)
    return a, b, c, d, e, f, g, h


@triton.jit
def _softmax(Score, Live, Out, N: tl.constexpr, HIGH: tl.constexpr, LOW: tl.constexpr, POLY: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, N)
    mask = tl.load(Live + (row // 16) * N + cols)
    score = tl.load(Score + row * N + cols, mask, other=-float("inf"))
    peak = tl.max(score, 0)
    short = tl.sum(mask.to(tl.int32), 0) < 8

    # Stream one wave at a time. Reuse the output as scratch so even at
    # N=2048 only 64 exponentials need FP64 temporaries at once.
    lanes = tl.full((8,), 0.0, tl.float32)
    for start in range(0, N, 64):
        col = start + tl.arange(0, 64)
        live = tl.load(Live + (row // 16) * N + col, col < N, other=False)
        x = tl.load(Score + row * N + col, live, other=0.0)
        weight = tl.where(live, _exp(tl.where(live, x - peak, 0.0), HIGH, LOW, POLY), 0.0)
        tl.store(Out + row * N + col, weight, col < N)
        a, b, c, d, e, f, g, h = _eight(tl.trans(tl.reshape(weight, (8, 8))), 8)
        lanes = lanes + a + b + c + d + e + f + g + h

    a, b, c, d, e, f, g, h = _eight(lanes, 1)
    # All weights are nonnegative. Keep each rounded prefix visible to LLVM.
    # Without abs, gfx90a SLP can sum e,f,g before adding the a..d prefix.
    scalar = a
    for term in tl.static_range(1, 8):
        scalar = tl.abs(scalar + (a, b, c, d, e, f, g, h)[term])
    # Protect the AVX2 tree too. Otherwise SLP can fold it into the lane sums.
    even = tl.abs(a + e) + tl.abs(c + g)
    odd = tl.abs(b + f) + tl.abs(d + h)
    tree = tl.abs(even) + tl.abs(odd)
    total = tl.where(short, scalar, tree)
    inv = (1.0 / total.to(tl.float64)).to(tl.float32)
    tl.debug_barrier()
    ptr = Out + row * N + cols
    tl.store(ptr, tl.load(ptr) * inv)


def eligible(phase, shape):
    """The experiment supplies the phase after checking for one cold TP1 request."""
    if phase == "cold":
        return shape in ((6, 16, 16), (7, 16, 16))
    return phase == "graph" and shape == (1, 16, 128)


def probabilities(score, live, *, phase, reference):
    """Preserve the caller's original path outside the three measured shapes."""
    if not (
        eligible(phase, score.shape)
        and score.is_cuda
        and score.dtype == torch.float32
        and live.shape == (len(score), score.size(2))
        and live.dtype == torch.bool
        and score.device == live.device
        and score.is_contiguous()
        and live.is_contiguous()
    ):
        return reference(score, live)
    result = torch.empty_like(score)
    _softmax[(len(score) * 16,)](
        score, live, result, score.size(-1), _HIGH, _LOW, _POLY, allow_flush_denorm=False, **OPTS
    )
    return result


def bind(target, engine, *, reference):
    """Select the short path in an isolated worker with the cached, fused target."""
    from vllm_cdna2.models.mistral5_nano import vocab_head

    cfg = engine.vllm_config
    graph = target.decode_graph
    bank = target.model
    ops = getattr(bank, "ordered", None)
    if (
        target.tp != 1
        or target.draft
        or not target.prefill
        or target.context_limit != 4096
        or target.vocab_head_mode != vocab_head.CACHED_FP32
        or graph is None
        or graph.failed
        or graph.four
        or graph.pending_head
        or bank.tp != 1
        or not bank.serial_projections
        or ops is None
        or not ops.prefill
        or ops.prefill_kernel != "off"
        or getattr(ops, "fusion", None) is None
        or ops.fusion.enabled != {"conv": True, "rms": True}
        or not getattr(getattr(ops, "experiments", None), "router", False)
        or cfg.num_speculative_tokens
        or cfg.cache_config.enable_prefix_caching
        or getattr(cfg, "kv_transfer_config", None) is not None
        or cfg.scheduler_config.max_num_seqs != 2
        or cfg.scheduler_config.max_num_batched_tokens != 512
        or cfg.model_config.max_model_len != 4096
        or engine.has_unfinished_requests()
    ):
        raise ValueError("Expected the idle cached Nano short-prompt profile")

    def short(score, live):
        phase = "graph" if ops.experiments.active else "cold"
        return probabilities(score, live, phase=phase, reference=reference)

    return short
