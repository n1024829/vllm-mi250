"""Greedy full-vocabulary projection for single tokens or verification windows.

Each rank emits one score and global ID per row. Call merge again on gathered
rank winners to preserve deterministic low-ID tie breaking across TP ranks.
"""

import triton
import triton.language as tl


@triton.jit
def _best(scores, ids):
    maximum = tl.max(scores, 0)
    winner = tl.min(tl.where(scores == maximum, ids, 2147483647), 0)
    return maximum, winner


@triton.jit
def vocab_tile(X, W, Scores, Ids, Base, K: tl.constexpr, V: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    tl.static_assert(K % BK == 0 and V % BN == 0)
    row = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1)
    n = block * BN + tl.arange(0, BN)
    acc = tl.full((BN, BK), 0.0, tl.float32)
    for start in range(0, K, BK):
        col = start + tl.arange(0, BK)
        x = tl.load(X + row * K + col)
        w = tl.load(W + n[:, None].to(tl.int64) * K + col[None, :])
        acc += x[None, :].to(tl.float32) * w.to(tl.float32)
    values = tl.sum(acc, 1)
    score, winner = _best(values, Base + n)
    dest = row * (V // BN) + block
    tl.store(Scores + dest, score)
    tl.store(Ids + dest, winner)


@triton.jit
def merge(Scores, Ids, Out, Top, N: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1)
    col = block * B + tl.arange(0, B)
    pos = row * N + col
    scores = tl.load(Scores + pos, col < N, other=-float("inf"))
    ids = tl.load(Ids + pos, col < N, other=2147483647)
    value, token = _best(scores, ids)
    dest = row * ((N + B - 1) // B) + block
    tl.store(Out + dest, value)
    tl.store(Top + dest, token)


def launch(x, w, base, buffers, *, bn=16, bk=128):
    """Use caller-owned FP32 and int32 pair buffers for every reduction stage."""
    rows, k = x.size()
    v, columns = w.size()
    if (
        not rows
        or not v
        or columns != k
        or k % bk
        or v % bn
        or base < 0
        or base + v > 262144
        or bn not in (8, 16, 32)
        or bk not in (64, 128)
    ):
        raise ValueError("Invalid tiled vocabulary")
    width = v // bn
    widths = [width]
    while widths[-1] > 1:
        widths.append((widths[-1] + 255) // 256)
    if len(buffers) != len(widths) or any(
        tuple(buf.size()) != (rows, n) for pair, n in zip(buffers, widths) for buf in pair
    ):
        raise ValueError("Invalid score scratch")
    options = dict(num_warps=2, num_stages=1, enable_fp_fusion=False)
    vocab_tile[(rows, width)](x, w, *buffers[0], base, K=k, V=v, BN=bn, BK=bk, **options)
    for i, n in enumerate(widths[1:]):
        merge[(rows, n)](*buffers[i], *buffers[i + 1], N=widths[i], B=256, **options)
    return buffers[-1]
