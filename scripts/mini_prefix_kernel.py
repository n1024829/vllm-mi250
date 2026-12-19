# SPDX-License-Identifier: Apache-2.0
# Derived from the Mini parity target reader, copyright contributors to vLLM.
"""Appended to the private Mini attention module after its private-tile helper."""

from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["num_splits"])
def _reader_prefix(
    Q, K, V, Bias, Out, Lse, BlockTable, SeqLens, CuSeqlensQ, scale_log2,
    num_splits, num_tokens: tl.constexpr,
    stride_qt: tl.constexpr, stride_qh: tl.constexpr,
    stride_kb: tl.constexpr, stride_kp: tl.constexpr, stride_kh: tl.constexpr,
    stride_vb: tl.constexpr, stride_vp: tl.constexpr, stride_vh: tl.constexpr,
    stride_bt: tl.constexpr, stride_bh: tl.constexpr,
    stride_ot: tl.constexpr, stride_oh: tl.constexpr, stride_lh, stride_table,
    GROUP: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr, E_PAD: tl.constexpr,
    WINDOW: tl.constexpr, DRAFT: tl.constexpr, SPLIT: tl.constexpr,
    BLOCK_Q: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_N: tl.constexpr,
    READERS: tl.constexpr,
):
    tl.static_assert(READERS == 2 or READERS == 4)
    tl.static_assert(PAGE == 32 and BLOCK_N == 64 and D == 128)
    tl.static_assert(BLOCK_Q == 8 and BLOCK_H == 4 and GROUP == 3)
    tl.static_assert(SPLIT and not DRAFT and WINDOW == -1)
    index = tl.program_id(0)
    kv_head = tl.program_id(1)
    owners = tl.arange(0, READERS)
    lengths = tl.load(CuSeqlensQ + owners + 1) - tl.load(CuSeqlensQ + owners)
    # Never inspect a padding lane's page table. Only complete historical
    # tiles are candidates, so the shared dot never needs a causal mask.
    past = tl.load(SeqLens + owners) - lengths
    stop = tl.min(tl.where(lengths > 0, past, 0), 0) // BLOCK_N
    rows = tl.arange(0, READERS * BLOCK_Q * BLOCK_H)
    req = rows // (BLOCK_Q * BLOCK_H)
    q_idx = rows // BLOCK_H % BLOCK_Q
    start = tl.load(CuSeqlensQ + req)
    token = (start + q_idx).to(tl.int64)
    head = kv_head * GROUP + rows % BLOCK_H
    live = (start + q_idx < tl.load(CuSeqlensQ + req + 1)) & (rows % BLOCK_H < GROUP)
    d = tl.arange(0, D)
    q = tl.load(Q + token[:, None] * stride_qt + head[:, None] * stride_qh + d[None, :],
                live[:, None], other=0.0)
    key0 = tl.cdiv(tl.load(SeqLens + req), 128) * 128 - E_PAD
    bias_rows = Bias + token * stride_bt + head * stride_bh - key0
    # Each split checks its own sequence of tiles. Divergence hands the
    # current tile and all remaining work in this split to the original math.
    while index < stop:
        table = BlockTable + index * 2
        first = tl.load(table)
        second = tl.load(table + 1)
        same = (tl.load(table + owners * stride_table) == first) & (
            tl.load(table + owners * stride_table + 1) == second)
        if tl.min(same.to(tl.int32), 0) == 1:
            col = tl.arange(0, BLOCK_N)
            page = tl.where(col < PAGE, first, second).to(tl.int64)
            slot = col % PAGE
            k = tl.load(K + (page * stride_kb + slot * stride_kp + kv_head * stride_kh)[:, None]
                        + d[None, :])
            s = tl.dot(q, tl.trans(k)) * scale_log2
            keys = index * BLOCK_N + col
            bias = tl.load(bias_rows[:, None] + keys[None, :],
                           live[:, None] & (keys[None, :] >= key0[:, None]), other=0.0)
            s = s + bias.to(tl.float32) * 1.4426950408889634
            peak = tl.max(s, 1)
            ref = tl.where(peak == float("-inf"), 0.0, peak)
            p = tl.math.exp2(s - ref[:, None])
            mass = tl.sum(p, 1)
            v = tl.load(V + (page * stride_vb + slot * stride_vp + kv_head * stride_vh)[:, None]
                        + d[None, :])
            acc = tl.dot(p.to(v.dtype), v)
            dst = token + index.to(tl.int64) * num_tokens
            keep = live & (mass > 0.0)
            divisor = tl.where(keep, mass, 1.0)
            tl.store(Out + dst[:, None] * stride_ot + head[:, None] * stride_oh + d[None, :],
                     acc / divisor[:, None], keep[:, None])
            tl.store(Lse + head * stride_lh + dst, peak + tl.math.log2(divisor), keep)
            index += num_splits
        else:
            stop = index

    for owner in range(0, READERS):
        if index * BLOCK_N < tl.load(SeqLens + owner):
            _prefix_private(  # noqa: F821 - generated from the parent kernel by mini_prefix_reader
                Q, K, V, Bias, Out, Lse, BlockTable, SeqLens, CuSeqlensQ, scale_log2,
                num_splits, num_tokens, stride_qt, stride_qh, stride_kb, stride_kp, stride_kh,
                stride_vb, stride_vp, stride_vh, stride_bt, stride_bh, stride_ot, stride_oh,
                stride_lh, stride_table, GROUP, D, PAGE, E_PAD, WINDOW, DRAFT, SPLIT,
                BLOCK_Q, BLOCK_H, BLOCK_N, owner, index,
            )
