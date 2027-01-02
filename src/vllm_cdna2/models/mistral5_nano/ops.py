# SPDX-License-Identifier: Apache-2.0
"""Nano paged index and MQA for gfx90a. All cache addresses are in bytes."""

import triton
import triton.language as tl

from vllm_cdna2.kernels.common.mxfp4.weights import _weights
from vllm_cdna2.models.mistral5.mistral5_ops import _e4m3_rne


def index_config(page, mfma):
    return dict(P=page, B=32 if mfma else 8, MFMA=mfma)


def index_options(mfma):
    from vllm_cdna2.models.mistral5.mistral5_launch import OPTIONS

    # With two waves the generic unaligned 32-key load spills scalar registers.
    return dict(OPTIONS, num_warps=8) if mfma else OPTIONS


def launch_index(cache, q, weights, table, requests, ends, scores, start, page, mfma):
    cfg = index_config(page, mfma)
    width = scores.shape[1]
    index_scores[(scores.shape[0], triton.cdiv(width, cfg["B"]))](
        cache,
        q,
        weights,
        table,
        requests,
        ends,
        scores,
        start,
        cache.stride(0),
        table.stride(0),
        width,
        **cfg,
        **index_options(mfma),
    )


@triton.jit
def partial_w2(X, W, S, Slots, Owners, End, Out, R, BM: tl.constexpr):
    """TP2 W2 epilogue. Return unweighted FP32 slots using the CDNA2 packed decoder."""
    block = tl.program_id(0).to(tl.int64)
    if BM == 1:
        n = tl.program_id(1) * 8 + tl.arange(0, 8)
        expert = tl.load(Owners + block).to(tl.int64)
        if (expert < 0) | (expert >= 512):
            return
        acc = tl.full((8, 128), 0.0, tl.float32)
        for start in range(0, 2048, 128):
            x = tl.load(X + block * 2048 + start + tl.arange(0, 128))
            w = _weights(W, S, expert * 768 + n[:, None], start, 2048, 8, 128, "packed")
            acc += w.to(tl.float32) * x[None, :].to(tl.float32)
        tl.store(Out + block * 768 + n, tl.sum(acc, 1))
    else:
        if block * BM >= tl.load(End):
            return
        expert = tl.load(Owners + block).to(tl.int64)
        if (expert < 0) | (expert >= 512):
            return
        n = tl.program_id(1) * 32 + tl.arange(0, 32)
        slot = tl.load(Slots + block * BM + tl.arange(0, BM)).to(tl.int64)
        live = (slot >= 0) & (slot < R)
        acc = tl.full((BM, 32), 0.0, tl.float32)
        for start in range(0, 2048, 64):
            x = tl.load(
                X + slot[:, None] * 2048 + start + tl.arange(0, 64)[None, :], live[:, None], other=0.0
            )
            w = _weights(W, S, expert * 768 + n[:, None], start, 2048, 32, 64, "packed")
            acc = tl.dot(x, tl.trans(w), acc)
        tl.store(Out + slot[:, None] * 768 + n[None, :], acc, live[:, None])


@triton.jit
def _encode(x, INDEX: tl.constexpr):
    # One independent exponent per 128-element row, also for tiled queries.
    peak = tl.max(tl.abs(x), len(x.shape) - 1)
    if INDEX:
        peak = tl.maximum(peak, 1.0e-10)
    # BF16 peak / 448 rounded up to a power of two (also at exact ties).
    bits = peak.to(tl.int32, bitcast=True)
    exp = (bits >> 23) - 8 + ((bits & 0x7FFFFF) > 0x600000).to(tl.int32)
    exp = tl.where(peak == 0.0, 0, tl.maximum(exp, 1))
    scale = (exp << 23).to(tl.float32, bitcast=True)
    inv = tl.where(exp == 0, 0.0, ((254 - exp) << 23).to(tl.float32, bitcast=True))
    if len(x.shape) == 2:
        inv = inv[:, None]
    y = tl.abs(_e4m3_rne(x * inv))
    u = y.to(tl.int32, bitcast=True)
    normal = (u >> 20) - 960
    code = tl.where(y < 0.015625, (y * 512.0).to(tl.int32), normal)
    sign = (x.to(tl.int32, bitcast=True) >> 24) & 128
    return (code | sign).to(tl.uint8), scale


@triton.jit
def _decode(raw):
    u = raw.to(tl.int32)
    mag = u & 127
    x = ((mag + 960) << 20).to(tl.float32, bitcast=True)
    x = tl.where(mag < 8, mag * 0.001953125, x)
    return tl.where((u & 128) != 0, -x, x)


@triton.jit
def _index_fp16(raw):
    # Adapted from vllm-project/vllm#71374 (176048b7), Apache-2.0.
    # The exponent bias differs by eight. Restore the scale *before* MFMA
    # so even the smallest nonzero finite E4M3FN value is normal in FP16.
    b = raw.to(tl.uint16)
    bits = ((b & 128) << 8) | ((b & 127) << 7)
    return (bits.to(tl.float16, bitcast=True) * 256.0).to(tl.float16)


@triton.jit
def store_rows(Cache, Slots, Key, KV, stride, P: tl.constexpr, DRAFT: tl.constexpr):
    # Each vLLM page holds [P,128] index bytes, [P] scales, then P KV rows.
    i = tl.program_id(0).to(tl.int64)
    slot = tl.load(Slots + i).to(tl.int64)
    if slot < 0:
        return
    page = Cache + (slot // P) * stride
    row = slot % P
    col = tl.arange(0, 128)
    x = tl.load(Key + i * 128 + col).to(tl.float32)
    code, scale = _encode(x, True)
    tl.store(page + row * 128 + col, code)
    tl.store((page + P * 128).to(tl.pointer_type(tl.float32)) + row, scale)
    base = page + P * 132
    if DRAFT:
        ptr = base.to(tl.pointer_type(tl.bfloat16)) + row * 512
        for j in tl.static_range(4):
            tl.store(ptr + j * 128 + col, tl.load(KV + i * 512 + j * 128 + col))
    else:
        dst = base + row * 528
        for j in tl.static_range(4):
            values = tl.load(KV + i * 512 + j * 128 + col).to(tl.float32)
            quant, s = _encode(values, False)
            tl.store(dst + j * 128 + col, quant)
            tl.store((dst + 512).to(tl.pointer_type(tl.float32)) + j, s)


@triton.jit
def index_scores(
    Cache,
    Q,
    Weights,
    Table,
    Req,
    Ends,
    Scores,
    start,
    stride,
    table_stride,
    score_stride,
    P: tl.constexpr,
    B: tl.constexpr,
    MFMA: tl.constexpr = False,
):
    # The 2049th query at a stride of 2**20 crosses INT32_MAX.
    i = tl.program_id(0).to(tl.int64)
    pos = start + tl.program_id(1) * B + tl.arange(0, B)
    req = tl.load(Req + i).to(tl.int64)
    in_tile = pos - start < score_stride
    valid = in_tile & (pos < tl.where(req >= 0, tl.load(Ends + i), 0))
    page = tl.load(Table + req * table_stride + pos // P, valid, other=-1).to(tl.int64)
    valid = valid & (page >= 0)
    offset = page * stride
    col = tl.arange(0, 128)
    row = pos % P
    data = tl.load(Cache + (offset + row * 128)[:, None] + col[None, :], valid[:, None], other=0)
    ptr = (Cache + offset + P * 128).to(tl.pointer_type(tl.float32))
    ks = tl.load(ptr + row, valid, other=0.0)
    if MFMA:
        # A 16-column MFMA tile for Nano's four index heads. Never read
        # another query to fill it, even when the next row is live.
        h = tl.arange(0, 16)
        x = tl.load(Q + (i * 4 + h[:, None]) * 128 + col[None, :], h[:, None] < 4, other=0.0)
        q, qs = _encode(x.to(tl.float32), True)
        w = tl.load(Weights + i * 4 + h, h < 4, other=0.0).to(tl.float32)
        dots = tl.dot(_index_fp16(data), tl.trans(_index_fp16(q)), out_dtype=tl.float32)
        scores = tl.sum(tl.maximum(dots, 0.0) * (qs * w)[None, :], 1)
    else:
        k = _decode(data)
        scores = tl.full((B,), 0.0, tl.float32)
        for h in tl.static_range(4):
            q, qs = _encode(tl.load(Q + (i * 4 + h) * 128 + col).to(tl.float32), True)
            dot = tl.sum(k * _decode(q)[None, :], 1)
            w = tl.load(Weights + i * 4 + h).to(tl.float32)
            scores += tl.maximum(dot, 0.0) * (qs * w)
    result = scores * ks * (512.0**-0.5)
    tl.store(Scores + i * score_stride + (pos - start), tl.where(valid, result, -float("inf")), in_tile)


@triton.jit
def _read_group(ptr, c, mask, GROUP: tl.constexpr, DRAFT: tl.constexpr):
    if DRAFT:
        addr = ptr.to(tl.pointer_type(tl.bfloat16)) + GROUP * 128
        return tl.load(addr[:, None] + c[None, :], mask[:, None], other=0.0).to(tl.float32)
    else:
        code = tl.load(ptr[:, None] + GROUP * 128 + c[None, :], mask[:, None], other=0)
        s = tl.load((ptr + 512).to(tl.pointer_type(tl.float32)) + GROUP, mask, other=0.0)
        return _decode(code) * s[:, None]


@triton.jit
def attend(
    Cache,
    Q,
    Table,
    Req,
    Ends,
    Ids,
    Out,
    stride,
    table_stride,
    P: tl.constexpr,
    DRAFT: tl.constexpr,
    TOP: tl.constexpr,
    B: tl.constexpr,
):
    # Online FP32 softmax over the selected rows. No dense context-sized gather.
    i = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    req = tl.load(Req + i).to(tl.int64)
    end = tl.where(req >= 0, tl.load(Ends + i), 0)
    c = tl.arange(0, 128)
    x = (i * 16 + head) * 256 + c
    q0 = tl.load(Q + x).to(tl.float32)
    q1 = tl.load(Q + x + 128).to(tl.float32)
    a = tl.full((128,), 0.0, tl.float32)
    b = tl.full((128,), 0.0, tl.float32)
    m = -float("inf")
    z = 0.0
    row_bytes: tl.constexpr = 1024 if DRAFT else 528
    for j in range(0, tl.minimum(end, TOP), B):
        lane = j + tl.arange(0, B)
        pos = tl.load(Ids + i * TOP + lane, lane < TOP, other=-1)
        valid = (pos >= 0) & (pos < end)
        page = tl.load(Table + req * table_stride + pos // P, valid, other=-1).to(tl.int64)
        valid = valid & (page >= 0)
        ptr = Cache + page * stride + P * 132 + (pos % P) * row_bytes
        k0 = _read_group(ptr, c, valid, 0, DRAFT)
        k1 = _read_group(ptr, c, valid, 1, DRAFT)
        score = tl.sum(k0 * q0[None, :] + k1 * q1[None, :], 1) * 0.0625
        score = tl.where(valid, score, -float("inf"))
        next_m = tl.maximum(m, tl.max(score, 0))
        safe = tl.where(next_m == -float("inf"), 0.0, next_m)
        old = tl.exp(m - safe)
        prob = tl.exp(score - safe)
        v0 = _read_group(ptr, c, valid, 2, DRAFT)
        v1 = _read_group(ptr, c, valid, 3, DRAFT)
        a = a * old + tl.sum(v0 * prob[:, None], 0)
        b = b * old + tl.sum(v1 * prob[:, None], 0)
        z = z * old + tl.sum(prob, 0)
        m = next_m
    inv = 1.0 / tl.maximum(z, 1.0)
    tl.store(Out + x, (a * inv).to(tl.bfloat16))
    tl.store(Out + x + 128, (b * inv).to(tl.bfloat16))


@triton.jit
def sparse_topk(Scores, Ends, Previous, Output, start, width, FINAL: tl.constexpr):
    """Rank one scalar score tile. Only non-final tiles spill packed winners."""
    row = tl.program_id(0)
    col = tl.arange(0, 4096)
    pos = start + col
    scores = tl.load(Scores + row * width + col, col < width, other=-float("inf"))
    bits = scores.to(tl.uint32, bitcast=True)
    # Map finite FP32 to unsigned increasing order, canonicalizing both zeros.
    magnitude = bits & 0x7FFFFFFF
    bits = tl.where(magnitude == 0, 0, bits)
    rank = bits ^ tl.where((bits & 0x80000000) != 0, 0xFFFFFFFF, 0x80000000)
    # Paged.check bounds absolute positions to 20 bits. Earlier wins ties.
    key = (rank.to(tl.int64) << 20) | (0xFFFFF - pos).to(tl.int64)
    live = pos < tl.load(Ends + row)
    # Propagate any malformed score to the first result, even across tiles.
    valid = tl.where(live, magnitude < 0x7F800000, bits == 0xFF800000)
    key = tl.where(valid, tl.where(live, key, 0), 1 << 52)
    winners = tl.topk(key, 2048)
    dst = tl.arange(0, 2048)
    if Previous is not None:
        # Bitonic split of two descending lists. Each discarded minimum
        # has at least 2048 keys ahead of it in the combined ordering.
        other = tl.load(Previous + row * 2048 + (2047 - dst))
        winners = tl.sort(tl.maximum(winners, other), descending=True)
    if FINAL:
        ids = 0xFFFFF - (winners.to(tl.int32) & 0xFFFFF)
        ids = tl.where(winners == 0, -1, ids)
        tl.store(Output + row * 2048 + dst, tl.where(winners == (1 << 52), -2, ids))
    else:
        tl.store(Output + row * 2048 + dst, winners)
