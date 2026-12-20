"""Component-only routing for one or two full Mini verification blocks."""

import triton
import triton.language as tl


@triton.jit
def _verify_plan(Ids, Sorted, Experts, Padded, R: tl.constexpr):
    # Each slot examines the same 64 or 128 ids. Only the first occurrence
    # of an expert owns its tile. No host count, atomics or prefix workspace.
    tl.static_assert(R == 64 or R == 128)
    block = tl.program_id(0)
    if block == 0:
        tl.store(Padded, R * 16)
    e = tl.load(Ids + block)
    slots = tl.arange(0, R)
    hit = tl.load(Ids + slots) == e
    first = tl.min(tl.where(hit, slots, R), 0)
    count = tl.sum(hit.to(tl.int32), 0)
    # At most one slot per expert per row for a valid top-eight selection.
    # Mark invalid input separately so the diagnostic can reject it.
    if count > 16:
        tl.store(Experts + block, -2)
        return
    if first != block:
        tl.store(Experts + block, -1)
        return
    tl.store(Experts + block, e)
    dst = Sorted + block * 16
    cols = tl.arange(0, 16)
    if count <= 2:
        last = tl.max(tl.where(hit, slots, -1), 0)
        tl.store(dst + cols, tl.where(cols < count, tl.where(cols == 0, first, last), R))
    else:
        rank = tl.cumsum(hit.to(tl.int32), 0) - 1
        tl.store(dst + tl.maximum(rank, 0), slots, hit)
        tl.store(dst + cols, R, cols >= count)
