"""Isolated ordered Nano GDP projection with wider one-row loads for #220."""

import triton
import triton.language as tl

ROWS = (3072, 9216, 4608, 72, 24, 1536)
WIDTH = 3072
OPTIONS = dict(num_warps=1, num_stages=1, enable_fp_fusion=False)


@triton.jit
def _pair(x, w, acc):
    x0, x1 = tl.split(tl.trans(tl.reshape(x, (2, 8))))
    w0, w1 = tl.split(tl.permute(tl.reshape(w, (8, 2, 8)), (0, 2, 1)))
    acc = acc + w0 * x0[None, :]
    return acc + w1 * x1[None, :]


@triton.jit
def _project(X, Q, Key, V, Beta, Decay, Gate, Y, K: tl.constexpr, COLUMNS: tl.constexpr):
    tl.static_assert(K == 3072)
    tl.static_assert(COLUMNS == 16 or COLUMNS == 32)
    # All six allocations start on an eight-output boundary.
    first = tl.program_id(0) * 8
    key_start: tl.constexpr = 3072
    v_start: tl.constexpr = key_start + 9216
    beta_start: tl.constexpr = v_start + 4608
    decay_start: tl.constexpr = beta_start + 72
    gate_start: tl.constexpr = decay_start + 24
    if first < key_start:
        base = Q + first * K
    elif first < v_start:
        base = Key + (first - key_start) * K
    elif first < beta_start:
        base = V + (first - v_start) * K
    elif first < decay_start:
        base = Beta + (first - beta_start) * K
    elif first < gate_start:
        base = Decay + (first - decay_start) * K
    else:
        base = Gate + (first - gate_start) * K

    rows = tl.arange(0, 8)
    acc = tl.full((8, 8), 0.0, tl.float32)
    for i in range(K // COLUMNS):
        col = i * COLUMNS + tl.arange(0, COLUMNS)
        x = tl.load(X + col)
        w = tl.load(base + rows[:, None] * K + col[None, :])
        xf = (x.to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        wf = (w.to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        # Keep each successive group of eight in its original position.
        if COLUMNS == 32:
            a, b = tl.split(tl.trans(tl.reshape(xf, (2, 16))))
            c, d = tl.split(tl.permute(tl.reshape(wf, (8, 2, 16)), (0, 2, 1)))
            acc = _pair(a, c, acc)
            acc = _pair(b, d, acc)
        else:
            acc = _pair(xf, wf, acc)

    lo, hi = tl.split(tl.permute(tl.reshape(acc, (8, 2, 4)), (0, 2, 1)))
    one, two = tl.split(tl.reshape(lo + hi, (8, 2, 2)))
    p, q = tl.split(one + two)
    tl.store(Y + first + rows, p + q)


def launch(x, weights, columns):
    """Caller checks TP1, one active slot, graph phase and the six weight names."""
    import torch

    if not (
        type(columns) is int
        and columns in (16, 32)
        and x.is_cuda
        and x.shape == (1, WIDTH)
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and len(weights) == len(ROWS)
        and all(
            w.device == x.device and w.shape == (n, WIDTH) and w.dtype == x.dtype and w.is_contiguous()
            for w, n in zip(weights, ROWS, strict=True)
        )
    ):
        raise ValueError("Expected one contiguous Nano BF16 row, six ordered matrices and 16 or 32 columns")
    y = torch.empty((1, sum(ROWS)), dtype=torch.float32, device=x.device)
    args = [t.view(torch.uint16) for t in (x, *weights)]
    compiled = _project[(sum(ROWS) // 8,)](*args, y, WIDTH, columns, **OPTIONS)
    return y, compiled


def project(x, weights, columns):
    y, _ = launch(x, weights, columns)
    return y.bfloat16().split((sum(ROWS[:3]), *ROWS[3:]), dim=-1)
