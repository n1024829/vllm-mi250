# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Diagnostic thin and packed projections adapted from the grouped kernel."""

from vllm.triton_utils import tl, triton

from vllm_cdna2.models.inkling2.backend.ops.cdna2 import _e2m1, _e4m3


@triton.jit
def _thin_mm(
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
    head = Sorted + block * BM
    first = tl.load(head).to(tl.int64) // REPEAT
    second = tl.load(head + 1).to(tl.int64)
    other = tl.where(second < R, second // REPEAT, first)
    narrow = tl.load(head + 2) == R
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    group: tl.constexpr = 16 if NV else 32
    pack: tl.constexpr = 2 if NV else 1
    for start in range(0, K, BK):
        col = start + k
        if narrow:
            a0 = tl.load(A + first * K + col)
            a1 = tl.load(A + other * K + col)
            rows = tl.arange(0, BM)
            a = tl.where(rows[:, None] == 0, a0[None, :], a1[None, :])
            a = tl.where(r[:, None] < R, a, tl.full((), 0, a.dtype))
        else:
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


@triton.jit
def _packed_mm(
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
                repl = raw.to(tl.uint32) * 0x1001
                hb = ((repl & 0x00070007) << 9) | ((repl & 0x00080008) << 12)
                pair = tl.join(hb.to(tl.uint16), (hb >> 16).to(tl.uint16))
                q0 = tl.reshape(pair, (BN, BK)).to(tl.float16, bitcast=True)
                u = s.to(tl.int32)
                sb = tl.where((u & 127) == 127, 0x7E00, (u & 127) << 7) | ((u & 128) << 8)
                s0 = sb.to(tl.uint16).to(tl.float16, bitcast=True)
                q = q0 * tl.full((), 16384.0, tl.float16)
                scale = s0 * tl.full((), 256.0, tl.float16)
                w = tl.reshape(tl.reshape(q, (BN, BK // 16, 16)) * scale[:, :, None], (BN, BK))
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
