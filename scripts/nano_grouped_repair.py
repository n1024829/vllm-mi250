"""Diagnostic grouped projections for prevalidated Nano MXFP4 banks.

The two radii are empirical screens. An unmarked dot can still round
differently from the ordered reduction. Never use a mask as proof of
equivalence or as a substitute for inspecting the original errors.
"""

import triton
import triton.language as tl

from vllm_cdna2.kernels.common.mxfp4.weights import _weights
from vllm_cdna2.models.mistral5_nano.ordered_mx import _accumulate, _expert_stream, _finish


@triton.jit
def _round_word(x):
    # Round finite interval endpoints explicitly, preserving the sign of zero.
    bits = x.to(tl.uint32, bitcast=True)
    return (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16


@triton.jit
def estimate(
    X,
    W,
    S,
    Sorted,
    Owners,
    End,
    Out,
    Flag,
    R,
    K: tl.constexpr,
    N: tl.constexpr,
    REPEAT: tl.constexpr,
    BM: tl.constexpr,
    STRIPED: tl.constexpr = False,
):
    """Use the grouped slot order for both the estimate and its absolute mass."""
    tl.static_assert((K == 768 and REPEAT == 10) or (K == 4096 and REPEAT == 1))
    tl.static_assert(N % 32 == 0 and (BM == 16 or BM == 32))
    block = tl.program_id(0)
    if STRIPED:
        # Keep eight neighbouring route blocks in flight across column tiles.
        # End also masks the last, potentially incomplete, strip.
        block += 8 * tl.program_id(2)
    if block * BM >= tl.load(End):
        return
    expert = tl.load(Owners + block).to(tl.int64)
    if (expert < 0) | (expert >= 512):
        return
    col = tl.program_id(1) * 32 + tl.arange(0, 32)
    row = expert * N + col[:, None]
    slot = tl.load(Sorted + block * BM + tl.arange(0, BM)).to(tl.int64)
    valid = (slot >= 0) & (slot < R)
    z = tl.full((BM, 32), 0.0, tl.float32)
    mass = tl.full((BM, 32), 0.0, tl.float32)
    for start in range(0, K, 64):
        pos = (slot // REPEAT)[:, None] * K + start + tl.arange(0, 64)[None, :]
        a = tl.load(X + pos, valid[:, None], other=0.0)
        w = _weights(W, S, row, start, K, 32, 64, "packed")
        z = tl.dot(a, tl.trans(w), z, out_dtype=tl.float32)
        ax = tl.abs(a.to(tl.float32)).to(tl.bfloat16)
        aw = tl.abs(w.to(tl.float32)).to(tl.bfloat16)
        mass = tl.dot(ax, tl.trans(aw), mass, out_dtype=tl.float32)
    if K == 768:
        radius = tl.maximum(tl.abs(z) / 32768.0, mass / 1048576.0)
    else:
        radius = tl.maximum(tl.abs(z) / 8192.0, mass / 524288.0)
    lower = _round_word(z - radius)
    upper = _round_word(z + radius)
    index = slot[:, None] * N + col[None, :]
    tl.store(Out + index, z.to(tl.bfloat16), valid[:, None])
    tl.store(Flag + index, (lower != upper).to(tl.uint8), valid[:, None])


@triton.jit
def repair(X, W, S, Ids, Out, Flag, K: tl.constexpr, N: tl.constexpr, REPEAT: tl.constexpr):
    """Revisit eight contiguous outputs at a time without host compaction."""
    tl.static_assert(N % 8 == 0)
    slot = tl.program_id(0).to(tl.int64)
    pos = slot * N + tl.program_id(1) * 8 + tl.arange(0, 8)
    if tl.max(tl.load(Flag + pos).to(tl.int32), 0) == 0:
        return
    # Match the ordered prefill loads while retaining the eight-column mask.
    _expert_stream(X, W, S, Ids, Out, K, N, REPEAT, 8)


@triton.jit
def compact(Flag, N: tl.constexpr):
    """Stable partition in place within one 128-column tile of one slot."""
    col = tl.arange(0, 128)
    start = tl.program_id(1) * 128
    flag = Flag + tl.program_id(0).to(tl.int64) * N + start
    live = start + col < N
    selected = tl.load(flag + col, live, other=0).to(tl.int32)
    count = tl.sum(selected, 0)
    rank = tl.cumsum(selected, 0)
    # Both populations get unique destinations. All offsets fit in seven bits.
    dst = tl.where(selected != 0, rank - 1, count + col - rank)
    tl.store(flag + dst, tl.where(selected != 0, col, 255).to(tl.uint8), live)


@triton.jit
def repair_packed(X, W, S, Ids, Out, Flag, K: tl.constexpr, N: tl.constexpr, REPEAT: tl.constexpr):
    """Stream groups of eight flagged columns using the ordered K sequence."""
    tl.static_assert(N % 8 == 0)
    B: tl.constexpr = 8
    token = tl.program_id(0).to(tl.int64)
    start_col = tl.program_id(1) * B
    offsets = tl.load(Flag + token * N + start_col + tl.arange(0, B)).to(tl.int32)
    valid = offsets < 128
    if tl.max(valid.to(tl.int32), 0) == 0:
        return
    rows = (start_col // 128) * 128 + tl.where(valid, offsets, 0)
    # Match _expert_stream, including the four partial sums and BF16 store.
    expert = tl.load(Ids + token).to(tl.int64)
    names = expert * N + rows[:, None]
    base = token // REPEAT * K
    sums = tl.full((B, 4), 0.0, tl.float32)
    for start in range(0, K, 128):
        w = _weights(W, S, names, start, K, B, 128, "packed")
        a = tl.load(X + base + start + tl.arange(0, 128))
        w_lo, w_hi = tl.split(tl.permute(tl.reshape(w, (B, 2, 64)), (0, 2, 1)))
        a_lo, a_hi = tl.split(tl.permute(tl.reshape(a, (2, 64)), (1, 0)))
        w0, w1 = tl.split(tl.permute(tl.reshape(w_lo, (B, 2, 32)), (0, 2, 1)))
        a0, a1 = tl.split(tl.permute(tl.reshape(a_lo, (2, 32)), (1, 0)))
        sums = _accumulate(sums, w0, a0, B)
        sums = _accumulate(sums, w1, a1, B)
        w2, w3 = tl.split(tl.permute(tl.reshape(w_hi, (B, 2, 32)), (0, 2, 1)))
        a2, a3 = tl.split(tl.permute(tl.reshape(a_hi, (2, 32)), (1, 0)))
        sums = _accumulate(sums, w2, a2, B)
        sums = _accumulate(sums, w3, a3, B)
    tl.store(Out + token * N + rows, _finish(sums, B), valid)
