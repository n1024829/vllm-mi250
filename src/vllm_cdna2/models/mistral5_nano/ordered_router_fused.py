"""Opt-in fused router selection for single-row Mistral 5 graph decode.

The router logits projection is unchanged. This kernel replaces only the eager
SLEEF sigmoid, bias ranking, stable top-ten selection and gain normalisation
with the same FP32/FP64 rounding sequence. SLEEF coefficients and licence are
from ordered_sigmoid.py (Boost Software License 1.0, LICENSE-SLEEF.txt).
"""

import torch
import triton
import triton.language as tl

from vllm_cdna2.models.mistral5_nano.ordered_sigmoid import _HIGH, _LOW, _POLY

OPTIONS = dict(num_warps=1, num_stages=1, enable_fp_fusion=False)
N = 512
TOP = 10


@triton.jit
def _vector_exp(x, HIGH: tl.constexpr, LOW: tl.constexpr, POLY: tl.constexpr):
    # Same operation order as ordered_sigmoid.vector_exp and ordered_fusion.
    t = tl.maximum(-200.0, tl.minimum(200.0, x * 1.4426950408889634))
    lower = tl.floor(t)
    frac = t - lower
    odd = (lower.to(tl.int32) & 1) != 0
    n = lower + ((frac > 0.5) | ((frac == 0.5) & odd)).to(tl.float32)
    k = n.to(tl.float64)
    residual = (x.to(tl.float64) - k * HIGH).to(tl.float32)
    residual = (residual.to(tl.float64) - k * LOW).to(tl.float32)
    r = residual.to(tl.float64)
    p = tl.full(x.shape, POLY[0], tl.float32)
    for i in tl.static_range(1, 6):
        p = (p.to(tl.float64) * r + POLY[i]).to(tl.float32)
    square = (residual * residual).to(tl.float64)
    mantissa = 1.0 + (r + square * p.to(tl.float64)).to(tl.float32)
    first = tl.maximum(-126, tl.minimum(127, n.to(tl.int32)))
    second = n.to(tl.int32) - first
    e = mantissa * ((second + 127) << 23).to(tl.float32, bitcast=True)
    e = e * ((first + 127) << 23).to(tl.float32, bitcast=True)
    return tl.where(x > 100, float("inf"), tl.where(x < -104, 0.0, e))


@triton.jit
def _select(
    Logits,
    Bias,
    Gains,
    Ids,
    HIGH: tl.constexpr,
    LOW: tl.constexpr,
    POLY: tl.constexpr,
    LOGIT_BIAS: tl.constexpr,
):
    offs = tl.arange(0, 512)
    x = tl.load(Logits + offs)
    bias = tl.load(Bias + offs)
    e = _vector_exp(-x, HIGH, LOW, POLY)
    denom = tl.full((512,), 1.0, tl.float32) + e
    scores = (1.0 / denom.to(tl.float64)).to(tl.float32)
    # Bias changes only the ranking key. Both models normalize the original scores.
    adjusted = x + bias if LOGIT_BIAS else scores + bias

    remaining = offs >= 0
    lanes = tl.arange(0, 16)
    selected_w = tl.zeros((16,), tl.float32)
    selected_ids = tl.zeros((16,), tl.int32)
    for k in tl.static_range(10):
        best = tl.max(tl.where(remaining, adjusted, -float("inf")), 0)
        chosen = remaining & (adjusted == best)
        idx = tl.min(tl.where(chosen, offs, 512), 0)
        w = tl.sum(tl.where(offs == idx, scores, 0.0), 0)
        selected_w = tl.where(lanes == k, w, selected_w)
        selected_ids = tl.where(lanes == k, idx, selected_ids)
        remaining = remaining & (offs != idx)

    # The reference folds the scalar tail first, then the eight lanes in order.
    t8 = tl.sum(tl.where(lanes == 8, selected_w, 0.0), 0)
    t9 = tl.sum(tl.where(lanes == 9, selected_w, 0.0), 0)
    total = t8 + t9
    for j in tl.static_range(8):
        tj = tl.sum(tl.where(lanes == j, selected_w, 0.0), 0)
        total = total + tj
    scale = tl.full((16,), 3.16, tl.float32)
    gains = (selected_w.to(tl.float64) / total.to(tl.float64)).to(tl.float32) * scale
    mask = lanes < 10
    tl.store(Gains + lanes, gains, mask=mask)
    tl.store(Ids + lanes, selected_ids, mask=mask)


@triton.jit
def _route(Logits, Bias, Gains, Ids, HIGH: tl.constexpr, LOW: tl.constexpr, POLY: tl.constexpr):
    _select(Logits, Bias, Gains, Ids, HIGH, LOW, POLY, False)


@triton.jit
def _flash_route(Logits, Bias, Gains, Ids, HIGH: tl.constexpr, LOW: tl.constexpr, POLY: tl.constexpr):
    _select(Logits, Bias, Gains, Ids, HIGH, LOW, POLY, True)


def launch(logits, bias):
    return _launch(_route, logits, bias)


def launch_flash(logits, bias):
    return _launch(_flash_route, logits, bias)


def _launch(kernel, logits, bias):
    if (
        not isinstance(logits, torch.Tensor)
        or not isinstance(bias, torch.Tensor)
        or logits.shape != (1, N)
        or bias.shape != (N,)
        or logits.dtype != torch.float32
        or bias.dtype != torch.float32
        or not logits.is_cuda
        or not bias.is_cuda
        or logits.device != bias.device
        or not logits.is_contiguous()
        or not bias.is_contiguous()
    ):
        raise ValueError("Expected single-row ordered FP32 router logits and bias")
    gains = torch.empty((1, TOP), dtype=torch.float32, device=logits.device)
    ids = torch.empty((1, TOP), dtype=torch.int32, device=logits.device)
    kernel[(1,)](logits, bias, gains, ids, _HIGH, _LOW, _POLY, **OPTIONS)
    return gains, ids
