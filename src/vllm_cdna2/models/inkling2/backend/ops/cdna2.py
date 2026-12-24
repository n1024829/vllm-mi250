# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packed Inkling experts for CDNA2. The MFMA operands are 16-bit floats."""

import torch
from vllm.triton_utils import tl, triton

from vllm_cdna2.kernels.common.inkling import (
    _e2m1,
    _e4m3,
    _quantize_rows,
)
from vllm_cdna2.kernels.common.inkling import (
    _rn_div as _rn_div,
)
from vllm_cdna2.kernels.common.inkling import (
    _round_e2m1 as _round_e2m1,
)
from vllm_cdna2.kernels.common.inkling import (
    _round_e4m3 as _round_e4m3,
)
from vllm_cdna2.runtime import profile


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
            pos = start // pack + tl.arange(0, BK // pack)
            raw = tl.load(W + wrow * (K // pack) + pos[None, :])
            idx = start // group + tl.arange(0, BK // group)
            s = tl.load(S + wrow * (K // group) + idx[None, :])
            if NV:
                pair = tl.join(raw & 15, raw >> 4)
                codes = tl.reshape(pair, (BN, BK)).to(tl.int32)
                if LOADER == 2:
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
                if LOADER == 2:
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
