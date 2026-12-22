# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packed Inkling experts for CDNA2. The MFMA operands are 16-bit floats."""

import torch
from vllm.triton_utils import tl, triton

from vllm_cdna2.models.inkling2_mini import fusion_ops as fusion  # noqa: F401
from vllm_cdna2.models.inkling2_mini.fusion_ops import _mini_activation
from vllm_cdna2.runtime import profile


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
    # (tests/models/inkling2/test_cdna2.py activation_reference) can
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
    tl.store(Out + row * K + cols, tl.reshape(result, (B,)), cols < K)


# Only the explicit offline/device probe supplies a tiled bank.
MINI_TILED_LOADER = 3


@triton.jit
def _grouped_mm(
    A,
    W,
    S,
    RowMax,
    WeightMax,
    Den,
    Sorted,
    Experts,
    Padded,
    Out,
    R,
    K: tl.constexpr,
    N: tl.constexpr,
    REPEAT: tl.constexpr,
    NV: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    LOADER: tl.constexpr = 0,
):
    block = tl.program_id(0)
    if block * BM >= tl.load(Padded):
        return
    e = tl.load(Experts + block).to(tl.int64)
    if e < 0:
        return
    r = tl.load(Sorted + block * BM + tl.arange(0, BM)).to(tl.int64)
    src = r // REPEAT
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    group: tl.constexpr = 16 if NV else 32
    pack: tl.constexpr = 2 if NV else 1
    for start in range(0, K, BK):
        col = start + k
        a = tl.load(A + src[:, None] * K + col[None, :], r[:, None] < R, other=0)
        wrow = e * N + n[:, None]
        if LOADER:
            if LOADER == 3:
                # Experimental Mini bank: 32 columns of codes followed by
                # their scales for each K step. BN only partitions columns.
                tl.static_assert((BN == 16 or BN == 32) and N % 32 == 0)
                tl.static_assert(K % BK == 0 and BK == (128 if NV else 64))
                code_bytes: tl.constexpr = BK // pack
                scale_bytes: tl.constexpr = BK // group
                tile = (wrow // 32) * (K // BK) + start // BK
                base = tile * (32 * (code_bytes + scale_bytes))
                codes_at = base + (n[:, None] % 32) * code_bytes
                scales_at = base + 32 * code_bytes + (n[:, None] % 32) * scale_bytes
                raw = tl.load(W + codes_at + tl.arange(0, code_bytes)[None, :])
                s = tl.load(W + scales_at + tl.arange(0, scale_bytes)[None, :])
            else:
                pos = start // pack + tl.arange(0, BK // pack)
                raw = tl.load(W + wrow * (K // pack) + pos[None, :])
                idx = start // group + tl.arange(0, BK // group)
                s = tl.load(S + wrow * (K // group) + idx[None, :])
            if NV:
                pair = tl.join(raw & 15, raw >> 4)
                codes = tl.reshape(pair, (BN, BK)).to(tl.int32)
                if LOADER == 2 or LOADER == 3:
                    # Low to high nibbles are twice the E2M1 magnitudes.
                    # Signed int32 spelling of 0xC8643210 for Triton's shift.
                    mag = (-932957680 >> ((codes & 7) * 4)) & 15
                    q = tl.where(codes < 8, mag.to(tl.float32), -mag.to(tl.float32)) * 0.5
                else:
                    q = _e2m1(codes)
                scale = _e4m3(s)
                w = tl.reshape(tl.reshape(q, (BN, BK // 16, 16)) * scale[:, :, None], (BN, BK)).to(tl.float16)
            else:
                exponent = s.to(tl.int32)
                scale = tl.where(
                    exponent == 0,
                    tl.full((), 2.0**-127, tl.float32),
                    (exponent << 23).to(tl.float32, bitcast=True),
                )
                scale = tl.where(exponent == 255, float("nan"), scale)
                if LOADER == 2 or LOADER == 3:
                    # Exact exponent rebias including subnormals via IEEE FP16.
                    u = raw.to(tl.int32)
                    bits = ((u & 127) << 7) | ((u & 128) << 8)
                    q = bits.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32) * 256.0
                    q = tl.where((u & 127) == 127, float("nan"), q)
                else:
                    q = _e4m3(raw)
                w = tl.reshape(tl.reshape(q, (BN, BK // 32, 32)) * scale[:, :, None], (BN, BK)).to(
                    tl.bfloat16
                )
        else:
            raw = tl.load(W + wrow * (K // pack) + col[None, :] // pack)
            s = tl.load(S + wrow * (K // group) + col[None, :] // group)
            if NV:
                nibble = (raw.to(tl.int32) >> ((col[None, :] & 1) * 4)) & 15
                w = (_e2m1(nibble) * _e4m3(s)).to(tl.float16)
            else:
                exponent = s.to(tl.int32)
                scale = tl.where(
                    exponent == 0,
                    tl.full((), 2.0**-127, tl.float32),
                    (exponent << 23).to(tl.float32, bitcast=True),
                )
                scale = tl.where(exponent == 255, float("nan"), scale)
                w = (_e4m3(raw) * scale).to(tl.bfloat16)
        acc = tl.dot(a, tl.trans(w), acc)
    if NV:
        amax = tl.load(RowMax + src, r < R, other=0)
        outer = (amax * tl.load(WeightMax + e)) * tl.div_rn(1.0, 1536.0 * tl.load(Den))
        acc = acc * outer[:, None]
    tl.store(Out + r[:, None] * N + n[None, :], acc.to(tl.bfloat16), r[:, None] < R)


def project(x, weight, scales, amax, denominator, routing, rows, repeat, *, prepared=None):
    """Compute both formats in routed-slot order. Remote slots contribute zero."""
    sorted_ids, expert_ids, padded = routing
    m, k = x.shape
    n = weight.shape[1]
    nv = amax is not None
    assert x.is_contiguous() and k % 64 == 0 and n % 32 == 0
    if prepared is None:
        act = torch.empty_like(x, dtype=torch.float16 if nv else torch.bfloat16)
        row_max = x.new_empty(m, dtype=torch.float32)
        _quantize_rows[(m,)](x, act, row_max, k, triton.next_power_of_2(k), nv, enable_fp_fusion=False)
    else:
        if (
            repeat != 1
            or m != rows
            or k != 1152
            or n != 2304
            or weight.shape[0] != 128
            or x.dtype != (torch.float16 if nv else torch.bfloat16)
            or prepared.dtype != torch.float32
            or prepared.shape != (m,)
            or prepared.device != x.device
            or not prepared.is_contiguous()
        ):
            raise ValueError("Invalid prepared Mini W2 operands")
        act, row_max = x, prepared
    out = x.new_zeros((rows, n), dtype=torch.bfloat16)
    # The native aligner allocates for every global expert. Its local mapped
    # tiles are dense at the front, so bound launches using this EP shard.
    active_experts = min(weight.shape[0], rows)
    max_blocks = active_experts + (rows - active_experts) // 16
    loader, bn, bk = 0, 32, 64
    if profile().tuned and weight.shape[0] == 128 and n == 2304 and k in (1152, 2304):
        loader, bn, bk = ((2, 32, 128), (2, 32, 64))[0 if nv else 1]
    _grouped_mm[(min(expert_ids.numel(), max_blocks), n // bn)](
        act,
        weight.view(torch.uint8),
        scales.view(torch.uint8),
        row_max,
        amax if nv else row_max,
        denominator if nv else row_max,
        sorted_ids,
        expert_ids,
        padded,
        out,
        rows,
        k,
        n,
        repeat,
        nv,
        16,
        bn,
        bk,
        LOADER=loader,
        num_warps=2 if loader else 4,
        num_stages=1,
        enable_fp_fusion=False,
        **({"waves_per_eu": 3} if loader and rows == 8 else {}),
    )
    return out


MINI_FUSION = profile().fusion


@triton.jit
def _mini_prepare(Pairs, Gamma, Table, Out, RowMax, K: tl.constexpr, B: tl.constexpr, NV: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, B)
    x = _mini_activation(Pairs, Gamma, Table, row, K, B).to(tl.float32)
    nonfinite = (x != x) | (tl.abs(x) == float("inf"))
    if tl.sum(nonfinite.to(tl.int32), 0) != 0:
        nan = tl.full((B,), float("nan"), tl.float32)
        tl.store(Out + row * K + cols, nan, cols < K)
        tl.store(RowMax + row, float("nan"))
        return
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
    tl.store(Out + row * K + cols, tl.reshape(result, (B,)), cols < K)


def prepare(pairs, gamma, table, nv):
    m = pairs.shape[0]
    act = pairs.new_empty((m, 1152), dtype=torch.float16 if nv else torch.bfloat16)
    maxima = pairs.new_empty(m, dtype=torch.float32)
    _mini_prepare[(m,)](
        pairs.view(torch.int32),
        gamma,
        table,
        act,
        maxima,
        1152,
        2048,
        nv,
        num_warps=4,
        num_stages=1,
        enable_fp_fusion=False,
    )
    return act, maxima
