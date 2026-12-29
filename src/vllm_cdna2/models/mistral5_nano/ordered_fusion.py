# Exponential coefficients from SLEEF, Copyright Naoki Shibata and contributors 2010 - 2025.
# Distributed under the Boost Software License 1.0, see LICENSE-SLEEF.txt.
"""Independent ordered GDP experiments for the opt-in Nano TP1 candidate."""

import torch
import triton
import triton.language as tl

from vllm_cdna2.models.mistral5_nano.ordered_device import OPTS, _sum_lanes
from vllm_cdna2.models.mistral5_nano.ordered_sigmoid import _HIGH, _LOW, _POLY


@triton.jit
def _vector_exp(x, HIGH: tl.constexpr, LOW: tl.constexpr, POLY: tl.constexpr):
    # Mirror ordered_sigmoid.vector_exp, including round-to-nearest-even.
    # Bound the integer conversion outside the live exponent range.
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
def _conv_silu(
    H, W, Y, N: tl.constexpr, B: tl.constexpr, HIGH: tl.constexpr, LOW: tl.constexpr, POLY: tl.constexpr
):
    col = tl.program_id(0) * B + tl.arange(0, B)
    pos = tl.program_id(1) * N + col
    z = tl.load(H + pos).to(tl.float32) * tl.load(W + col * 4).to(tl.float32)
    for i in tl.static_range(1, 4):
        z += tl.load(H + pos + i * N).to(tl.float32) * tl.load(W + col * 4 + i).to(tl.float32)
    denom = 1.0 + _vector_exp(-z, HIGH, LOW, POLY)
    tl.store(Y + pos, (z.to(tl.float64) / denom.to(tl.float64)).to(tl.float32))


def conv_silu(history, kernel, *, flash=False, flash_tp8=False):
    if flash_tp8 and not flash:
        raise ValueError("Five-head layout is Flash only")
    channels = 3520 if flash_tp8 else 28160 if flash else 16896
    block = 64 if flash_tp8 else 128
    rows = len(history) - 3
    if not (
        1 <= rows <= 512
        and history.shape == (rows + 3, channels)
        and kernel.shape == (channels, 4)
        and history.dtype == kernel.dtype == torch.bfloat16
        and history.device == kernel.device
        and history.is_contiguous()
        and kernel.is_contiguous()
    ):
        raise ValueError("Expected contiguous Mistral BF16 history and four taps")
    y = history.new_empty((rows, channels))
    _conv_silu[(channels // block, rows)](history, kernel, y, channels, block, _HIGH, _LOW, _POLY, **OPTS)
    return y


@triton.jit
def _gate(G, Table, pos):
    return tl.load(Table + tl.load(G + pos).to(tl.int32))


@triton.jit
def _gated_rms(X, G, Table, W, Y, H: tl.constexpr):
    row = tl.program_id(0)
    d = tl.arange(0, 32)
    pos = row * 64 + d
    w = row % H * 64 + d
    a = tl.load(X + pos).to(tl.float32) * _gate(G, Table, pos)
    b = tl.load(X + pos + 32).to(tl.float32) * _gate(G, Table, pos + 32)
    # The N=64 case of ordered_device._rms_scale.
    total = _sum_lanes(a * a + b * b, 32)
    mean = (total.to(tl.float64) / 64).to(tl.float32)
    root = tl.sqrt((mean + 1.0e-5).to(tl.float64)).to(tl.float32)
    scale = (1.0 / root.to(tl.float64)).to(tl.float32)
    tl.store(Y + pos, a * scale * tl.load(W + w).to(tl.float32))
    tl.store(Y + pos + 32, b * scale * tl.load(W + w + 32).to(tl.float32))


def gated_rms(x, logits, table, weight, *, flash=False, flash_tp8=False):
    if flash_tp8 and not flash:
        raise ValueError("Five-head layout is Flash only")
    heads = 5 if flash_tp8 else 40 if flash else 24
    if not (
        1 <= len(x) <= 512
        and x.shape == (len(x), heads, 64)
        and logits.shape == (len(x), heads * 64)
        and table.shape == (65536,)
        and weight.shape == (heads, 64)
        and x.dtype == logits.dtype == weight.dtype == torch.bfloat16
        and table.dtype == torch.float32
        and all(t.device == x.device and t.is_contiguous() for t in (x, logits, table, weight))
    ):
        raise ValueError("Expected ordered Mistral readout, BF16 logits, gate table and RMS weights")
    y = torch.empty_like(x)
    _gated_rms[(len(x) * heads,)](x, logits.view(torch.uint16), table, weight, y, heads, **OPTS)
    return y
