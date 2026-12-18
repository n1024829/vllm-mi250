"""Finite FP32 Mini scores. The same kernel and wrapper go into the two trial wheels."""
import triton
import triton.language as tl


@triton.jit
def _wave64_select8(Scores, Logits, Ids, Selected, PACK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, 128)
    score = tl.load(Scores + row * 128 + col)
    if PACK:
        # Monotone FP32 rank, merging both signed zero encodings. Reverse the
        # low seven bits of the expert index order so lower IDs win ties.
        bits = score.to(tl.uint32, bitcast=True)
        bits = tl.where((bits & 0x7fffffff) == 0, 0, bits).to(tl.uint32)
        rank = bits ^ tl.where((bits >> 31) != 0, 0xffffffff, 0x80000000).to(tl.uint32)
        keys = (rank.to(tl.int64) << 7) | (127 - col).to(tl.int64)
    for k in tl.static_range(8):
        if PACK:
            best = tl.max(keys, 0)
            idx = 127 - (best & 127).to(tl.int32)
            keys = tl.where(keys == best, -1, keys)
        else:
            idx = tl.argmax(score, 0, tie_break_left=True)
            score = tl.where(col == idx, -float("inf"), score)
        val = tl.load(Logits + row * 128 + idx)
        tl.store(Ids + row * 8 + k, idx.to(tl.int64))
        tl.store(Selected + row * 8 + k, val)


def wave64_select(scores, logits, packed):
    import torch
    if (logits.ndim != 2 or logits.shape[1] != 128 or scores.shape != logits.shape
            or not scores.is_contiguous() or not logits.is_contiguous()
            or scores.dtype != torch.float32 or logits.dtype != torch.float32
            or scores.device != logits.device or not logits.is_cuda):
        raise ValueError("Expected dense FP32 Mini scores and logits on one GPU")
    n = logits.shape[0]
    ids = torch.empty((n, 8), device=logits.device, dtype=torch.int64)
    raw = torch.empty((n, 8), device=logits.device, dtype=torch.float32)
    _wave64_select8[(n,)](scores, logits, ids, raw, packed,
                          num_warps=1, num_stages=1, enable_fp_fusion=False)
    return ids, raw
