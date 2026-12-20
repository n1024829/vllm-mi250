# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packed Inkling experts for CDNA2. The MFMA operands are 16-bit floats."""

import torch
from vllm.triton_utils import tl, triton

from vllm_cdna2.models.inkling2.backend.ops.cdna2 import (
    _grouped_mm,
    _rn_div,
    _round_e2m1,
    _round_e4m3,
)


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
def _small_activation(Pairs, Gamma, Table, row, K: tl.constexpr, B: tl.constexpr):
    # Little-endian gfx90a. One aligned i32 load per interleaved BF16
    # pair avoids the cross-wave split and masks inactive table reads.
    col = tl.arange(0, B)
    bits = tl.load(Pairs + row * K + col, col < K, other=0)
    gate_sigmoid = tl.load(Table + (bits & 65535), col < K, other=0.0)
    up = tl.load(Table + 65536 + ((bits >> 16) & 65535), col < K, other=0.0)
    gamma = tl.load(Gamma + row)
    return ((gate_sigmoid * up) * gamma).to(tl.bfloat16)


@triton.jit
def _small_activate(Pairs, Gamma, Table, Out, K: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, B)
    x = _small_activation(Pairs, Gamma, Table, row, K, B)
    tl.store(Out + row * K + col, x, col < K)


@triton.jit
def _small_sum8(Down, Padding, Out, H: tl.constexpr, BLOCK: tl.constexpr):
    token = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    if tl.load(Padding + token):
        tl.store(Out + token * H + col, 0.0)
        return
    # Historical ReduceOp<..., float, 4, 8> on the non-contiguous axis.
    # Preserve its four accumulators, including the initial positive zero.
    acc = tl.full((BLOCK,), 0.0, tl.float32)
    for i in tl.static_range(4):
        base = (token * 8 + i) * H + col
        first = tl.load(Down + base).to(tl.float32)
        second = tl.load(Down + base + 4 * H).to(tl.float32)
        acc += (0.0 + first) + second
    tl.store(Out + token * H + col, acc.to(tl.bfloat16))


@triton.jit
def _small_prepare(
    Pairs, Gamma, Table, Ids, Padding, First, Out, RowMax, K: tl.constexpr, B: tl.constexpr, NV: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, B)
    expert = tl.load(Ids + row)
    if (expert < First) | (expert >= First + 48) | tl.load(Padding + row // 8):
        return
    x = _small_activation(Pairs, Gamma, Table, row, K, B).to(tl.float32)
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


def small_combine(down, padding):
    """Per-rank BF16 partials. The caller still owns the TP all-reduce."""
    tokens = padding.numel()
    if (
        tokens < 1
        or padding.shape != (tokens,)
        or padding.dtype != torch.bool
        or down.shape != (tokens * 8, 4608)
        or down.dtype != torch.bfloat16
        or not down.is_contiguous()
        or not padding.is_contiguous()
        or down.device != padding.device
    ):
        raise ValueError("Invalid Small combine")
    out = down.new_empty((tokens, 4608))
    _small_sum8[(tokens, 18)](
        down, padding, out, H=4608, BLOCK=256, num_warps=1, num_stages=1, enable_fp_fusion=False
    )
    return out


def small_down(x, gamma, table, ids, padding, rank, weight, scales, amax, denominator, routing):
    """x is the interleaved W13 output. Supply the matching stock aligner result."""
    rows, n, k, repeat = ids.numel(), 4608, 2304, 1
    tokens = rows // 8
    nv = amax is not None
    if type(rank) is not int or not 0 <= rank < 8 or tokens == 0 or nv != (denominator is not None):
        raise ValueError("Invalid Small rank, routes or NV scale pair")
    expected = [
        (x, (rows, n), torch.bfloat16),
        (gamma, (tokens, 8), torch.float32),
        (table, (2, 65536), torch.float32),
        (ids, (tokens, 8), torch.int64),
        (padding, (tokens,), torch.bool),
        (weight, (48, n, k // (2 if nv else 1)), torch.uint8 if nv else torch.float8_e4m3fn),
        (scales, (48, n, k // (16 if nv else 32)), torch.float8_e4m3fn if nv else torch.uint8),
    ]
    if nv:
        expected.extend([(amax, (48,), torch.float32), (denominator, (1,), torch.float32)])
    if any(
        v.device != x.device or v.dtype != dtype or v.shape != shape or not v.is_contiguous()
        for v, shape, dtype in expected
    ):
        raise ValueError("Unexpected Small operand")
    sorted_ids, expert_ids, padded = routing
    if (
        any(v.device != x.device or v.dtype != torch.int32 or not v.is_contiguous() for v in routing)
        or padded.numel() != 1
        or sorted_ids.numel() < rows
    ):
        raise ValueError("Unexpected Small routing")
    act = x.new_zeros((rows, k), dtype=torch.float16 if nv else torch.bfloat16)
    row_max = x.new_zeros((rows,), dtype=torch.float32)
    # The 4-warp NV shape spills registers in the offline gfx90a compiler.
    _small_prepare[(rows,)](
        x.view(torch.int32),
        gamma,
        table,
        ids,
        padding,
        rank * 48,
        act,
        row_max,
        K=k,
        B=4096,
        NV=nv,
        num_warps=8 if nv else 4,
        num_stages=1,
        enable_fp_fusion=False,
    )
    out = x.new_zeros((rows, n), dtype=torch.bfloat16)
    # The native aligner allocates for every global expert. Its local mapped
    # tiles are dense at the front, so bound launches using this EP shard.
    active_experts = min(weight.shape[0], rows)
    max_blocks = active_experts + (rows - active_experts) // 16
    _grouped_mm[(min(expert_ids.numel(), max_blocks), n // 32)](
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
        32,
        64,
        num_warps=4,
        num_stages=1,
        enable_fp_fusion=False,
    )
    return out
