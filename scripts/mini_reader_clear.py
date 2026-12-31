"""Optional complement of Mini's per-row causal stores. Imported only by the reader probe."""

import triton
import triton.language as tl


@triton.jit
def _clear_suffix(Parts, Cu, Seq, N: tl.constexpr, T: tl.constexpr, Tiles: tl.constexpr, Block: tl.constexpr):
    row = tl.program_id(1)
    first = 0
    for request in tl.static_range(N):
        start = tl.load(Cu + request)
        end = tl.load(Cu + request + 1)
        # Absolute position of this query is seq - (end - row).
        last = tl.load(Seq + request) - (end - row)
        first = tl.where((row >= start) & (row < end), last // 64 + 1, first)
    cols = tl.arange(0, Block)
    for tile in range(first + tl.program_id(0), Tiles, tl.num_programs(0)):
        for group in tl.static_range(3):
            tl.store(Parts + ((tile * T + row) * 3 + group) * Block + cols, 0.0)


def clear(parts, cu, seq):
    tiles, tokens, heads, dim = parts.shape
    if heads not in (12, 24) or dim != 128 or not parts.is_contiguous():
        raise ValueError("Expected compact Mini partials")
    return _clear_suffix[(32, tokens)](parts, cu, seq, len(seq), tokens, tiles, heads * dim // 3, num_warps=4)
