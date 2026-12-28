"""One-row Nano GDP experiment. Keep six unscaled BF16 weights in place."""

import torch
import triton
import triton.language as tl

ROWS = (3072, 9216, 4608, 72, 24, 1536)
WIDTH = 3072
OPTIONS = dict(num_warps=1, num_stages=1, enable_fp_fusion=False)


@triton.jit
def _six(X, Q, Key, V, Beta, Decay, Gate, Y, K: tl.constexpr):
    # Every boundary is a multiple of eight. Each program reads one existing
    # contiguous weight allocation, with no pointer table in device memory.
    first = tl.program_id(0) * 8
    if first < 3072:
        base = Q + first * K
    elif first < 12288:
        base = Key + (first - 3072) * K
    elif first < 16896:
        base = V + (first - 12288) * K
    elif first < 16968:
        base = Beta + (first - 16896) * K
    elif first < 16992:
        base = Decay + (first - 16968) * K
    else:
        base = Gate + (first - 16992) * K
    # Preserve ordered_mv's lane assignment, FP32 operations and reduction.
    rows = tl.arange(0, 8)
    lane = tl.arange(0, 8)
    acc = tl.full((8, 8), 0.0, tl.float32)
    for i in range(K // 8):
        col = i * 8 + lane
        a = tl.load(X + col)
        w = tl.load(base + rows[:, None] * K + col[None, :])
        af = (a.to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        wf = (w.to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        acc = acc + wf * af[None, :]
    lo, hi = tl.split(tl.permute(tl.reshape(acc, (8, 2, 4)), (0, 2, 1)))
    one, two = tl.split(tl.reshape(lo + hi, (8, 2, 2)))
    p, q = tl.split(one + two)
    tl.store(Y + first + rows, p + q)


def launch(x, weights):
    if not (
        x.is_cuda
        and x.shape == (1, WIDTH)
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and len(weights) == len(ROWS)
        and all(
            w.device == x.device and w.shape == (n, WIDTH) and w.dtype == x.dtype and w.is_contiguous()
            for w, n in zip(weights, ROWS, strict=True)
        )
    ):
        raise ValueError("Expected one Nano decode row and six original GDP weights")
    y = torch.empty((1, sum(ROWS)), dtype=torch.float32, device=x.device)
    args = [t.view(torch.uint16) for t in (x, *weights)]
    kernel = _six[(sum(ROWS) // 8,)](*args, y, WIDTH, **OPTIONS)
    return y, kernel


def project(x, weights):
    y, _ = launch(x, weights)
    return y.bfloat16().split((sum(ROWS[:3]), *ROWS[3:]), dim=-1)
