# SPDX-License-Identifier: Apache-2.0
# Adapted from Mini's expert_candidates, fusion_ops and packed grouped projections.
"""Mistral 5 component kernels. Explicit opt-in, no vLLM registration."""
import triton
import triton.language as tl

from vllm_cdna2.kernels.common.nvfp4.packed_ops import _decode


@triton.jit
def _trunc_signed(raw, s, BN: tl.constexpr, BK: tl.constexpr):
    # scripts/expert_candidates.mx_body("trunc_signed"). The caller must
    # prevalidate every byte and scale before selecting this specialization.
    u = raw.to(tl.int8).to(tl.int16).to(tl.uint16, bitcast=True)
    h = (u << 7) & 0xbfff
    x = h.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    scale = ((s.to(tl.int32) + 8) << 23).to(tl.float32, bitcast=True)
    y = tl.reshape(tl.reshape(x, (BN, BK // 32, 32)) * scale[:, :, None], (BN, BK))
    bits = y.to(tl.uint32, bitcast=True) >> 16
    return bits.to(tl.uint16).to(tl.bfloat16, bitcast=True)


@triton.jit
def _weights(W, S, row, start, K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, MODE: tl.constexpr):
    tl.static_assert(K % BK == 0 and BK % 32 == 0)
    if MODE == "bf16":
        return tl.load(W + row * K + start + tl.arange(0, BK)[None, :])
    else:
        pack: tl.constexpr = 2 if MODE == "packed" else 1
        raw = tl.load(W + row * (K // pack) + start // pack + tl.arange(0, BK // pack)[None, :])
        s = tl.load(S + row * (K // 32) + start // 32 + tl.arange(0, BK // 32)[None, :])
        if MODE == "packed":
            return _decode(raw, s, "mxfp4", "packed", BN, BK)
        elif MODE == "trunc_signed":
            return _trunc_signed(raw, s, BN, BK)
        else:
            tl.static_assert(MODE == "lookup")
            return _decode(raw, s, "mxfp8", "lookup", BN, BK)


@triton.jit
def gemv(A, W, S, Ids, Out, E: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
         REPEAT: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, MODE: tl.constexpr):
    # Direct one-slot path for decode and short verification. No aligner,
    # replicated activations, host-visible counts or 15 inactive MFMA rows.
    tl.static_assert(N % BN == 0)
    slot = tl.program_id(0).to(tl.int64)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    if MODE == "packed":
        expert = tl.load(Ids + slot).to(tl.int64)
        if (expert < 0) | (expert >= E):
            tl.store(Out + slot*N + n, tl.full((BN,), 0., tl.float32))
            return
        row = expert * N + n[:, None]
    else:
        row = n[:, None].to(tl.int64)
    acc = tl.full((BN, BK), 0., tl.float32)
    for start in range(0, K, BK):
        a = tl.load(A + slot // REPEAT * K + start + tl.arange(0, BK))
        w = _weights(W, S, row, start, K, BN, BK, MODE)
        acc += w.to(tl.float32) * a[None, :].to(tl.float32)
    tl.store(Out + slot*N + n, tl.sum(acc, 1).to(tl.bfloat16))


@triton.jit
def prefill(A, W, S, Sorted, Owners, End, Out, R, E: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
            REPEAT: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, MODE: tl.constexpr):
    # BM=32 pairs two 16-row tiles with one weight load and decode. For
    # experts the caller supplies one owner per BM rows, reused by W1/W2.
    tl.static_assert(BM == 16 or BM == 32)
    block = tl.program_id(0)
    n = tl.program_id(1)*BN + tl.arange(0, BN)
    r = block.to(tl.int64)*BM + tl.arange(0, BM)
    if MODE == "packed":
        if block * BM >= tl.load(End):
            return
        expert = tl.load(Owners + block).to(tl.int64)
        if (expert < 0) | (expert >= E):
            return
        slot = tl.load(Sorted + r).to(tl.int64)
        row = expert * N + n[:, None]
    else:
        slot = r.to(tl.int64)
        row = (n[:, None] % N).to(tl.int64)
    valid = (slot >= 0) & (slot < R)
    acc = tl.full((BM, BN), 0., tl.float32)
    for start in range(0, K, BK):
        a = tl.load(A + (slot // REPEAT)[:, None] * K + start + tl.arange(0, BK)[None, :],
                    valid[:, None], other=0.)
        w = _weights(W, S, row, start, K, BN, BK, MODE)
        acc = tl.dot(a, tl.trans(w), acc)
    tl.store(Out + slot[:, None]*N + n[None, :], acc.to(tl.bfloat16), valid[:, None] & (n[None, :] < N))


@triton.jit
def _e4m3_rne(x):
    # Mini's RNE grid with a power-of-two reciprocal. Include subnormals.
    mag = tl.minimum(tl.abs(x), 448.)
    exponent = mag.to(tl.int32, bitcast=True) >> 23
    step = (tl.maximum(118, exponent - 3) << 23).to(tl.float32, bitcast=True)
    units = mag / step
    lo = tl.floor(units)
    frac = units - lo
    up = (frac > .5) | ((frac == .5) & ((lo.to(tl.int32) & 1) != 0))
    rounded = (lo + up.to(tl.float32)) * step
    return tl.where(x == 0., x, tl.where(x < 0., -rounded, rounded))


@triton.jit
def prepare_rows(X, Table, Out, K: tl.constexpr, B: tl.constexpr, ACT: tl.constexpr, MX: tl.constexpr):
    # Each program owns whole groups. Table contains the exact eager BF16
    # clamp, ReLU and square so W2 never needs a separate activation buffer.
    tl.static_assert(K % 32 == 0 and B % 32 == 0)
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1)*B + tl.arange(0, B)
    raw = tl.load(X + row*K + col, col < K, other=0.)
    if ACT:
        word = raw.to(tl.uint16, bitcast=True).to(tl.int32)
        raw = tl.load(Table + word)
    if not MX:
        tl.static_assert(ACT)
        tl.store(Out + row*K + col, raw, col < K)
        return
    groups = tl.reshape(raw.to(tl.float32), (B // 32, 32))
    peak = tl.max(tl.abs(groups), 1)
    # For BF16 peak the normalized mantissa crosses the threshold at
    # 448 / 256 = 1.75. Avoid a division at the exact power-of-two tie.
    bits = peak.to(tl.int32, bitcast=True)
    e = (bits >> 23) - 8 + ((bits & 0x7fffff) > 0x600000).to(tl.int32)
    # Match the eager FP32 ceil-to-power-of-two including very small groups.
    e = tl.where(peak == 0., 0, tl.maximum(e, 1))
    scale = (e << 23).to(tl.float32, bitcast=True)
    inv = tl.where(e == 0, 0., ((254-e) << 23).to(tl.float32, bitcast=True))
    result = _e4m3_rne(groups * inv[:, None]) * scale[:, None]
    bad = tl.sum(((groups != groups) | (tl.abs(groups) == float("inf"))).to(tl.int32), 1)
    y = tl.where(bad[:, None] != 0, float("nan"), result)
    tl.store(Out + row*K + col, tl.reshape(y, (B,)).to(tl.bfloat16), col < K)


@triton.jit
def combine(Down, Gains, Out, H: tl.constexpr, B: tl.constexpr):
    # Apply each unbiased gain once, after W2. Never consume a stale padded slot.
    token = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1)*B + tl.arange(0, B)
    acc = tl.full((B,), 0., tl.float32)
    for i in tl.static_range(10):
        slot = token * 10 + i
        gain = tl.load(Gains + slot)
        x = tl.load(Down + slot*H + col, col < H, other=0.)
        acc += tl.where(gain == 0., 0., x.to(tl.float32) * gain)
    tl.store(Out + token*H + col, acc.to(tl.bfloat16), col < H)


@triton.jit
def delta(Q, K, V, Beta, Decay, Initial, States, Out, HEADS: tl.constexpr, WIDTH: tl.constexpr,
          D: tl.constexpr, DV: tl.constexpr, B: tl.constexpr):
    # One owner per [head, value strip]. Keep state in FP32 registers through
    # all three ordered updates and every token, emitting restorable prefixes.
    tl.static_assert(WIDTH == 1 or WIDTH == 2 or WIDTH == 4)
    tl.static_assert(DV % B == 0)
    head = tl.program_id(0).to(tl.int64)
    v = tl.program_id(1)*B + tl.arange(0, B)
    d = tl.arange(0, D)
    offset = (head * DV + v[:, None]) * D + d[None, :]
    state = tl.load(Initial + offset)
    for i in range(WIDTH):
        row = i * HEADS + head
        state = state * tl.exp(tl.load(Decay + row))
        for j in tl.static_range(3):
            p = row*3 + j
            key = tl.load(K + p*D + d).to(tl.float32)
            key = key / tl.maximum(tl.sqrt(tl.sum(key*key, 0)), 1.e-12)
            value = tl.load(V + p*DV + v).to(tl.float32)
            error = value - tl.sum(state*key[None, :], 1)
            step = tl.load(Beta + p) * error
            state += step[:, None] * key[None, :]
        q = tl.load(Q + row*D + d).to(tl.float32)
        q = q / tl.maximum(tl.sqrt(tl.sum(q*q, 0)), 1.e-12)
        y = tl.sum(state*q[None, :], 1) * (D**-0.5)
        tl.store(States + i*HEADS*DV*D + offset, state)
        tl.store(Out + row*DV + v, y.to(tl.bfloat16))
