"""Bounded ordered Nano K-projection experiments for gfx90a. No serving dispatch."""

import torch
import triton
import triton.language as tl

# Rows per program, waves, groups of eight per load, loop unroll, stages.
# Keep the token tile fixed at 16. Include the original launch as an A/A check.
PLANS = (
    (8, 1, 1, 1, 1),
    (4, 1, 1, 1, 1),
    (16, 1, 1, 1, 1),
    (8, 2, 1, 1, 1),
    (16, 2, 1, 1, 1),
    (16, 4, 1, 1, 1),
    (8, 1, 1, 2, 1),
    (8, 1, 1, 4, 1),
    (8, 1, 1, 1, 2),
    (8, 1, 2, 1, 1),
    (8, 2, 2, 1, 1),
    (8, 2, 2, 1, 2),
    (8, 2, 4, 1, 1),
    (16, 4, 4, 1, 2),
)


@triton.jit
def _pair(a, w, acc, R: tl.constexpr):
    a0, a1 = tl.split(tl.permute(tl.reshape(a, (16, 2, 8)), (0, 2, 1)))
    w0, w1 = tl.split(tl.permute(tl.reshape(w, (R, 2, 8)), (0, 2, 1)))
    acc = acc + a0[:, None, :] * w0[None, :, :]
    return acc + a1[:, None, :] * w1[None, :, :]


@triton.jit
def _wide_load(X, W, Y, M, T, K: tl.constexpr, R: tl.constexpr, V: tl.constexpr, U: tl.constexpr):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    tokens = tl.program_id(1) * 16 + tl.arange(0, 16)
    acc = tl.full((16, R, 8), 0.0, tl.float32)
    tl.static_assert(K % (8 * V * U) == 0)
    for i in range(K // (8 * V * U)):
        for j in tl.static_range(U):
            col = (i * U + j) * (8 * V) + tl.arange(0, 8 * V)
            x = tl.load(X + tokens[:, None] * K + col[None, :], tokens[:, None] < T, other=0)
            w = tl.load(W + rows[:, None] * K + col[None, :], rows[:, None] < M, other=0)
            a = (x.to(tl.uint32) << 16).to(tl.float32, bitcast=True)
            b = (w.to(tl.uint32) << 16).to(tl.float32, bitcast=True)
            # Restore consecutive eight-element groups before the first add.
            if V == 1:
                acc = acc + a[:, None, :] * b[None, :, :]
            elif V == 2:
                acc = _pair(a, b, acc, R)
            else:
                tl.static_assert(V == 4)
                a0, a1 = tl.split(tl.permute(tl.reshape(a, (16, 2, 16)), (0, 2, 1)))
                b0, b1 = tl.split(tl.permute(tl.reshape(b, (R, 2, 16)), (0, 2, 1)))
                acc = _pair(a0, b0, acc, R)
                acc = _pair(a1, b1, acc, R)
    lo, hi = tl.split(tl.permute(tl.reshape(acc, (16 * R, 2, 4)), (0, 2, 1)))
    one, two = tl.split(tl.reshape(lo + hi, (16 * R, 2, 2)))
    p, q = tl.split(one + two)
    offsets = tokens[:, None] * M + rows[None, :]
    tl.store(Y + offsets, tl.reshape(p + q, (16, R)), mask=(tokens[:, None] < T) & (rows[None, :] < M))


def launch(x, w, plan):
    """Return FP32 results for bit checks before the unchanged separate output cast."""
    if (
        plan not in PLANS
        or not x.is_cuda
        or x.device != w.device
        or x.dtype != torch.bfloat16
        or w.dtype != torch.bfloat16
        or x.ndim != 2
        or w.ndim != 2
        or not x.is_contiguous()
        or not w.is_contiguous()
        or not 16 < len(x) <= 512
        or not 0 < len(w) <= 9216
        or x.shape[1] != 3072
        or w.shape[1] != 3072
    ):
        raise ValueError("Expected a declared Nano BF16 prefill configuration")
    r, waves, v, u, stages = plan
    output = torch.empty((len(x), len(w)), dtype=torch.float32, device=x.device)
    grid = (triton.cdiv(len(w), r), triton.cdiv(len(x), 16))
    kernel = _wide_load[grid](
        x.view(torch.uint16),
        w.view(torch.uint16),
        output,
        len(w),
        len(x),
        3072,
        r,
        v,
        u,
        num_warps=waves,
        num_stages=stages,
        enable_fp_fusion=False,
    )
    return output, kernel
