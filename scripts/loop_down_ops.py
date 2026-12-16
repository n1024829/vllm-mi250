"""Component only. One wave computes 16 consecutive Mini controller outputs."""

import triton
import triton.language as tl


@triton.jit
def _read_tile(P, start, BK: tl.constexpr, LANES: tl.constexpr):
    tile = tl.load(P + start)
    if LANES:
        # Four consecutive BF16s per lane. Restore the logical row and K axes.
        return tl.reshape(tl.permute(tl.reshape(tile, (BK // 4, 16, 4)), (1, 0, 2)), (16, BK))
    else:
        return tile


@triton.jit
def _loop_down(X, W, Y, T: tl.constexpr, BK: tl.constexpr, AHEAD: tl.constexpr, LANES: tl.constexpr):
    tl.static_assert(T == 1 or T == 2 or T == 8 or T == 16)
    tl.static_assert(4608 % BK == 0 and BK % 64 == 0)
    stream = tl.program_id(1)
    cols = tl.program_id(0) * 16 + tl.arange(0, 16)
    rows = tl.arange(0, 16)
    # Only repeat rows whose results are discarded. All addresses fit in i32.
    if LANES:
        offset = tl.arange(0, BK * 16)
        r = offset // 4 % 16
        k = offset // 64 * 4 + offset % 4
    else:
        r = rows[:, None]
        k = tl.arange(0, BK)[None, :]
    x = X + (stream * T + r % T) * 4608 + k
    w = W + (stream * 64 + tl.program_id(0) * 16 + r) * 4608 + k
    acc = tl.zeros((16, 16), tl.float32)
    if AHEAD:
        a = _read_tile(x, 0, BK, LANES)
        b = _read_tile(w, 0, BK, LANES)
        for start in range(BK, 4608, BK):
            next_a = _read_tile(x, start, BK, LANES)
            next_b = _read_tile(w, start, BK, LANES)
            acc = tl.dot(a, tl.trans(b), acc)
            a = next_a
            b = next_b
        acc = tl.dot(a, tl.trans(b), acc)
    else:
        for start in range(0, 4608, BK):
            a = _read_tile(x, start, BK, LANES)
            b = _read_tile(w, start, BK, LANES)
            acc = tl.dot(a, tl.trans(b), acc)
    y = Y + (stream * T + rows[:, None]) * 64 + cols[None, :]
    tl.store(y, acc.to(tl.bfloat16), rows[:, None] < T)
