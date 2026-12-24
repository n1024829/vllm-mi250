# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact Inkling activation and conversion helpers for the CDNA2 device kernels."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _e4m3(bits):
    mag = bits.to(tl.int32) & 127
    e = mag >> 3
    m = mag & 7
    power = ((e + 120) << 23).to(tl.float32, bitcast=True)
    value = tl.where(e == 0, m * (1.0 / 512), power * (1 + m * 0.125))
    value = tl.where(mag == 127, float("nan"), value)
    return tl.where((bits & 128) != 0, -value, value)


@triton.jit
def _round_e4m3(x):
    # RNE on the E4M3FN grid, including its subnormal interval. E4M3FN has
    # no infinity encoding: fail closed by propagating every non-finite input
    # as NaN instead of silently saturating it to a finite value.
    nonfinite = (x != x) | (tl.abs(x) == float("inf"))
    mag = tl.where(nonfinite, float("nan"), tl.minimum(tl.abs(x), 448.0))
    exponent = (mag.to(tl.int32, bitcast=True) >> 23) & 255
    step = (tl.maximum(118, exponent - 3) << 23).to(tl.float32, bitcast=True)
    scaled = mag / step
    lo = tl.floor(scaled)
    frac = scaled - lo
    up = (frac > 0.5) | ((frac == 0.5) & ((lo.to(tl.int32) & 1) != 0))
    rounded = (lo + up.to(tl.float32)) * step
    rounded = tl.where(x == 0, x, tl.where(x < 0, -rounded, rounded))
    return tl.where(nonfinite, float("nan"), rounded)


@triton.jit
def _round_e2m1(x):
    nonfinite = (x != x) | (tl.abs(x) == float("inf"))
    mag = tl.where(nonfinite, float("nan"), tl.abs(x))
    q = tl.where(mag > 0.25, 0.5, 0.0)
    q = tl.where(mag >= 0.75, 1.0, q)
    q = tl.where(mag > 1.25, 1.5, q)
    q = tl.where(mag >= 1.75, 2.0, q)
    q = tl.where(mag > 2.5, 3.0, q)
    q = tl.where(mag >= 3.5, 4.0, q)
    q = tl.where(mag > 5.0, 6.0, q)
    rounded = tl.where(x == 0, x, tl.where(x < 0, -q, q))
    return tl.where(nonfinite, float("nan"), rounded)


@triton.jit
def _e2m1(bits):
    mag = bits & 7
    value = tl.where(mag < 4, mag * 0.5, tl.where(mag < 6, mag - 2, 2 * mag - 8))
    return tl.where((bits & 8) != 0, -value, value)


@triton.jit
def _rn_div(a, b):
    # IEEE round-to-nearest fp32 division that the CPU source chain
    # (tests/gpu/test_cdna2.py activation_reference) can
    # reproduce bit-for-bit. a and b are fp32 tensors; wrap scalar
    # numerators with tl.full((), value, tl.float32). gfx90a has no
    # exact fp32 division: tl.div_rn lowers to v_rcp_f32 + Newton
    # refinement (2026-12-01 envelope record), which lands 1 ulp off
    # the correctly-rounded quotient often enough to flip e2m1/e4m3
    # tie elements - at the production shape (hidden 2304, E=128,
    # topk 8, 2026-12-09) that left the stored activation outside
    # BOTH exact chains at 4 input and 5 downstream elements. Compute
    # the quotient in f64 (ROCm's f64 division is the IEEE-correct
    # v_div_scale + v_rcp_f64 + Newton sequence) and round once to
    # f32. Double rounding is provably absent: the divisor is a dyadic
    # f32, so the odd part of its significand keeps the exact
    # quotient >= 2^-49 (relative) away from every f32 midpoint, far
    # beyond f64's 2^-53 granularity (validated over 18.2M divisors
    # incl. adversarial midpoint neighbourhoods). On hardware where
    # tl.div_rn is already correctly rounded this changes nothing.
    q = a.to(tl.float64) / b.to(tl.float64)
    # Materialise the f64 division: Triton's canonicaliser otherwise
    # folds fptrunc(divf(fpext, fpext)) back into an approximate f32
    # division (verified on triton 3.8 - the plain form emits the
    # same v_rcp_f32 + Newton sequence as tl.div_rn). The NaN guard
    # is a value-preserving select that the fold cannot see through.
    q = tl.where(q != q, float("nan"), q)
    return q.to(tl.float32)


@triton.jit
def _quantize_finite(x, RowMax, row, B: tl.constexpr, NV: tl.constexpr):
    # The three entry points check non-finite values and own their masked stores.
    if NV:
        amax = tl.max(tl.abs(x), 0)
        tl.store(RowMax + row, amax)
        enc = tl.minimum(_rn_div(tl.full((), 1536.0, tl.float32), amax), 3.4028234663852886e38)
        dec = _rn_div(tl.full((), 1.0, tl.float32), enc)
        outer = amax * (1.0 / 1536.0)
        groups = tl.reshape(x, (B // 16, 16))
        peak = tl.max(tl.abs(groups), 1)
        s6 = _round_e4m3(peak * (enc * (1.0 / 6.0)))
        s4 = _round_e4m3(peak * (enc * 0.25))
        inv6 = tl.minimum(_rn_div(tl.full((), 1.0, tl.float32), s6 * dec), 3.4028234663852886e38)
        inv4 = tl.minimum(_rn_div(tl.full((), 1.0, tl.float32), s4 * dec), 3.4028234663852886e38)
        r6 = _round_e2m1(groups * inv6[:, None]) * s6[:, None]
        r4 = _round_e2m1(groups * inv4[:, None]) * s4[:, None]
        err6 = tl.abs(r6 * outer - groups)
        err4 = tl.abs(r4 * outer - groups)
        # Same adjacent-pair MAE reduction and tie rule as the checkpoint.
        for width in tl.static_range(3, -1, -1):
            a, b = tl.split(tl.reshape(err6, (B // 16, 1 << width, 2)))
            err6 = a + b
            a, b = tl.split(tl.reshape(err4, (B // 16, 1 << width, 2)))
            err4 = a + b
        result = tl.where(tl.reshape(err4 < err6, (B // 16, 1)), r4, r6)
    else:
        groups = tl.reshape(x, (B // 32, 32))
        peak = tl.max(tl.abs(groups), 1)
        raw = peak * (1.0 / 448.0)
        e = (raw.to(tl.int32, bitcast=True) + 0x007FFFFF) >> 23
        e = tl.where(raw <= tl.full((), 2.0**-127, tl.float32), 0, tl.minimum(e, 254))
        scale = tl.maximum((e << 23).to(tl.float32, bitcast=True), tl.full((), 2.0**-127, tl.float32))
        inv = tl.where(e == 0, tl.full((), 2.0**127, tl.float32), tl.div_rn(1.0, scale))
        result = _round_e4m3(groups * inv[:, None]) * scale[:, None]
    return result


@triton.jit
def _quantize_rows(X, Out, RowMax, K: tl.constexpr, B: tl.constexpr, NV: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, B)
    x = tl.load(X + row * K + cols, cols < K, other=0).to(tl.float32)
    nonfinite = (x != x) | (tl.abs(x) == float("inf"))
    if tl.sum(nonfinite.to(tl.int32), 0) != 0:
        nan = tl.full((B,), float("nan"), tl.float32)
        tl.store(Out + row * K + cols, nan, cols < K)
        tl.store(RowMax + row, float("nan"))
        return
    result = _quantize_finite(x, RowMax, row, B, NV)
    tl.store(Out + row * K + cols, tl.reshape(result, (B,)), cols < K)


def activation_table(device):
    """One shared 512 KiB table per model, built before capture.

    BF16 has only 65536 bit patterns. Use the *same* device PyTorch
    primitives as the unfused forward, including on rare rounding ties.
    The two factors are FP32, and never enter the checkpoint.
    """
    raw = torch.arange(65536, device=device, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).float()
    sigmoid = raw.sigmoid()
    gate = 4 * (raw / 4).tanh()
    up = 25 * (raw / 25).tanh()
    return torch.stack((gate * sigmoid, up))


@triton.jit
def _gated_activation(Pairs, Gamma, Table, row, K: tl.constexpr, B: tl.constexpr):
    # Little-endian gfx90a. One aligned i32 load per interleaved BF16
    # pair avoids the cross-wave split and masks inactive table reads.
    col = tl.arange(0, B)
    bits = tl.load(Pairs + row * K + col, col < K, other=0)
    gate_sigmoid = tl.load(Table + (bits & 65535), col < K, other=0.0)
    up = tl.load(Table + 65536 + ((bits >> 16) & 65535), col < K, other=0.0)
    gamma = tl.load(Gamma + row)
    return ((gate_sigmoid * up) * gamma).to(tl.bfloat16)
