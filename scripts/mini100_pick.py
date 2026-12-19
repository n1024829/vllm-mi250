"""Greedy bundled TP1 draft. Spliced into the isolated DSpark ops module."""
import torch
from vllm.triton_utils import tl, triton

# STAGE

@triton.jit
def _pick_tile(X, Ids, N: tl.constexpr, V: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(1)
    start = tl.program_id(0) * B
    j = start + tl.arange(0, B)
    x = tl.load(X + row * N + j, j < V, other=-float("inf")).to(tl.float32)
    x = tl.where(x == x, x, -float("inf"))
    i = tl.argmax(x, axis=0, tie_break_left=True)
    tl.store(Ids + row * tl.cdiv(V, B) + tl.program_id(0), start + i)


@triton.jit
def _pick_finish(X, Ids, Out, N: tl.constexpr, T: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, B)
    ids = tl.load(Ids + row * T + j, j < T, other=0)
    x = tl.load(X + row * N + ids, j < T, other=-float("inf")).to(tl.float32)
    x = tl.where(x == x, x, -float("inf"))
    winner = tl.argmax(x, axis=0, tie_break_left=True)
    tl.store(Out + row, tl.load(Ids + row * T + winner).to(tl.int64))


def _pick_valid(logits, valid):
    rows, n = logits.shape
    tiles = triton.cdiv(valid, 1024)
    ids = logits.new_empty((rows, tiles), dtype=torch.int32)
    out = logits.new_empty(rows, dtype=torch.int64)
    _pick_tile[(tiles, rows)](logits, ids, n, valid, 1024, num_warps=4)
    _pick_finish[(rows,)](logits, ids, out, n, tiles, triton.next_power_of_2(tiles), num_warps=1)
    return out
