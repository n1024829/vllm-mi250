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


def probabilities(score, live):
    """Run only for the already validated 128-key single-row target graph."""
    if (
        score.shape != (1, 16, 128)
        or not score.is_cuda
        or score.dtype != torch.float32
        or live.shape != (1, 128)
        or live.dtype != torch.bool
        or live.device != score.device
        or not score.is_contiguous()
        or not live.is_contiguous()
    ):
        raise ValueError("Invalid Nano short graph probability inputs")
    result = torch.empty_like(score)
    kernel = _softmax[(16,)](score, live, result, 128, _HIGH, _LOW, _POLY, allow_flush_denorm=False, **OPTS)
    if kernel.n_spills:
        raise RuntimeError("Nano short graph softmax spilled")
    return result


def prefill_probabilities(score, live):
    """One wave per head, including a partial slice of a larger prefill."""
    if (
        score.ndim != 3
        or not 1 <= len(score) <= 64
        or score.shape[1:] != (16, 2048)
        or score.dtype != torch.float32
        or not score.is_cuda
        or live.shape != (len(score), 2048)
        or live.dtype != torch.bool
        or live.device != score.device
        or not score.is_contiguous()
        or not live.is_contiguous()
    ):
        raise ValueError("Invalid Nano prefill probability inputs")
    result = torch.empty_like(score)
    kernel = _softmax[(len(score) * 16,)](
        score, live, result, 2048, _HIGH, _LOW, _POLY, allow_flush_denorm=False, **OPTS
    )
    if kernel.n_spills:
        raise RuntimeError("Nano prefill softmax spilled")
    return result
