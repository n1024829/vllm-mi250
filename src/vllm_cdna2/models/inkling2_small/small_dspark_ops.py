"""Isolated Small TP8 greedy candidate. Keep the original BF16 add/softcap.

Gather packed pairs in rank order using the existing all-gather primitive.
The score uses the first 32-bit word, the global token ID the second.
"""

import triton
import triton.language as tl


@triton.jit
def _winner_tiles(Logits, Pairs, Valid, Offset, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    tile, row = tl.program_id(0), tl.program_id(1)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    score = tl.load(Logits + row.to(tl.int64) * WIDTH + col, col < Valid, -float("inf")).to(tl.float32)
    score = tl.where(score == score, score, -float("inf"))
    best = tl.max(score, 0)
    index = tl.min(tl.where((score == best) & (col < Valid), col + Offset, 2147483647), 0)
    dest = 2 * (row * tl.cdiv(WIDTH, BLOCK) + tile)
    tl.store(Pairs + dest, best.to(tl.int32, bitcast=True))
    tl.store(Pairs + dest + 1, index)


@triton.jit
def _winner_pairs(Pairs, Result, N: tl.constexpr, BLOCK: tl.constexpr, FINAL: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    pos = 2 * (row * N + col)
    bits = tl.load(Pairs + pos, col < N, 0)
    ids = tl.load(Pairs + pos + 1, col < N, 2147483647)
    score = tl.where(col < N, bits.to(tl.float32, bitcast=True), -float("inf"))
    best = tl.max(score, 0)
    index = tl.min(tl.where(score == best, ids, 2147483647), 0)
    if FINAL:
        tl.store(Result + row, index)
    else:
        tl.store(Result + row * 2, best.to(tl.int32, bitcast=True))
        tl.store(Result + row * 2 + 1, index)


def greedy_tp8(logits, rank, all_gather):
    """For future device tests only. Expects rank-local softcapped BF16 logits."""
    import torch

    rows, width = logits.shape
    if (
        not 0 <= rank < 8
        or width != 25128
        or not rows
        or logits.dtype != torch.bfloat16
        or not logits.is_contiguous()
        or not logits.is_cuda
    ):
        raise ValueError("Expected contiguous Small TP8 logits")
    tiles = triton.cdiv(width, 1024)
    valid = min(width, 200058 - rank * width)
    scratch = logits.new_empty((rows, tiles, 2), dtype=torch.int32)
    local = logits.new_empty((rows, 2), dtype=torch.int32)
    result = logits.new_empty((rows,), dtype=torch.long)
    _winner_tiles[(tiles, rows)](logits, scratch, valid, rank * width, width, 1024, num_warps=4)
    _winner_pairs[(rows,)](scratch, local, tiles, 32, False, num_warps=1)
    global_pairs = all_gather(local)
    if (
        global_pairs.shape != (rows, 16)
        or global_pairs.dtype != torch.int32
        or not global_pairs.is_contiguous()
        or global_pairs.device != logits.device
    ):
        raise ValueError("Expected eight gathered rank pairs")
    _winner_pairs[(rows,)](global_pairs, result, 8, 8, True, num_warps=1)
    return result
