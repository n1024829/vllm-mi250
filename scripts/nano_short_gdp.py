"""Private TP1 Nano experiment for one active prompt or one decode row."""

import triton
import triton.language as tl

ROWS = (3072, 9216, 4608, 72, 24, 1536)
WIDTH = 3072
OPTIONS = dict(num_warps=1, num_stages=1, enable_fp_fusion=False)


@triton.jit
def _project(X, Q, Key, V, Beta, Decay, Gate, Y, T, K: tl.constexpr, M: tl.constexpr, TILE: tl.constexpr):
    # All six output widths are multiples of eight. Each wave stays inside
    # one weight allocation and reads each weight for all active tokens.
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

    tokens = tl.arange(0, TILE)
    rows = tl.arange(0, 8)
    lane = tl.arange(0, 8)
    acc = tl.full((TILE, 8, 8), 0.0, tl.float32)
    for i in range(K // 8):
        col = i * 8 + lane
        x = tl.load(X + tokens[:, None] * K + col[None, :], mask=tokens[:, None] < T, other=0)
        w = tl.load(base + rows[:, None] * K + col[None, :])
        xf = (x.to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        wf = (w.to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        acc = acc + wf[None, :, :] * xf[:, None, :]

    # Preserve the lane tree in ordered_mv_tiled. Only the independent
    # (token, output) axes are flattened. Keep BF16 rounding separate.
    lo, hi = tl.split(tl.permute(tl.reshape(acc, (TILE * 8, 2, 4)), (0, 2, 1)))
    one, two = tl.split(tl.reshape(lo + hi, (TILE * 8, 2, 2)))
    p, q = tl.split(one + two)
    dst = tokens[:, None] * M + first + rows[None, :]
    tl.store(Y + dst, tl.reshape(p + q, (TILE, 8)), mask=tokens[:, None] < T)


def launch(x, weights):
    """Project up to 16 tokens of one request. The caller owns request and slot checks."""
    import torch

    if not (
        x.is_cuda
        and x.ndim == 2
        and 1 <= len(x) <= 16
        and x.shape[1] == WIDTH
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and len(weights) == len(ROWS)
        and all(
            w.device == x.device and w.shape == (n, WIDTH) and w.dtype == x.dtype and w.is_contiguous()
            for w, n in zip(weights, ROWS, strict=True)
        )
    ):
        raise ValueError("Expected 1–16 contiguous Nano inputs and six ordered BF16 matrices")
    tile = 1 << (len(x) - 1).bit_length()
    y = torch.empty((len(x), sum(ROWS)), dtype=torch.float32, device=x.device)
    args = [t.view(torch.uint16) for t in (x, *weights)]
    kernel = _project[(sum(ROWS) // 8,)](*args, y, len(x), WIDTH, sum(ROWS), tile, **OPTIONS)
    return y, kernel


def project(x, weights):
    """Return QKV, beta, decay and output gate as views with the original token order."""
    y, _ = launch(x, weights)
    return y.bfloat16().split((sum(ROWS[:3]), *ROWS[3:]), dim=-1)
