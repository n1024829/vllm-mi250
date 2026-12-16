"""Offline-only compact verifier planner. The two projections share one route tuple."""
import triton
import triton.language as tl


@triton.jit
def _compact(Ids, Sorted, Experts, Padded, R: tl.constexpr):
    tl.static_assert(R == 64 or R == 128)
    i = tl.arange(0, R)
    ids = tl.load(Ids + i)
    keys = tl.sort(ids * R + i)
    expert = keys // R
    slot = keys % R
    prev = tl.gather(keys, tl.maximum(i - 1, 0), axis=0)
    first = (i == 0) | (prev // R != expert)
    invalid = (ids < 0) | (ids >= 128) | ((~first) & ((prev % R) // 8 == slot // 8))
    if tl.sum(invalid.to(tl.int32), 0) != 0:
        tl.store(Padded, 0)
        tl.store(Experts + i, -1)
        return
    owner = tl.cumsum(first.to(tl.int32), 0) - 1
    count = tl.sum(first.to(tl.int32), 0)
    tl.store(Padded, count * 16)
    tl.store(Experts + owner, expert, first)
    tl.store(Experts + i, -1, i >= count)
    # Binary search the previous 15 slots. Legal routes contain at most
    # one choice per token for this expert, so a tile can never overflow.
    rank = tl.full((R,), 0, tl.int32)
    for j in tl.static_range(4):
        test = rank + (8 >> j)
        other = tl.gather(keys, tl.maximum(i - test, 0), axis=0)
        rank = tl.where((i >= test) & (other // R == expert), test, rank)
    tl.store(Sorted + owner * 16 + rank, slot)
    last = (i == R - 1) | (tl.gather(keys, tl.minimum(i + 1, R - 1), axis=0) // R != expert)
    col = tl.arange(0, 16)
    tl.store(Sorted + owner[:, None] * 16 + col[None, :], R,
             last[:, None] & (col[None, :] > rank[:, None]))
