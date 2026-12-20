"""Unscaled BF16 projections with eight independent FP32 partial sums per row."""

import triton
import triton.language as tl


@triton.jit
def ordered_mv(X, W, Y, M, K: tl.constexpr):
    token = tl.program_id(1)
    rows = tl.program_id(0) * 8 + tl.arange(0, 8)
    lane = tl.arange(0, 8)
    acc = tl.full((8, 8), 0.0, tl.float32)
    for i in range(K // 8):
        col = i * 8 + lane
        a = tl.load(X + token * K + col)
        w = tl.load(W + rows[:, None] * K + col[None, :], mask=rows[:, None] < M, other=0)
        af = (a.to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        wf = (w.to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        acc = acc + wf * af[None, :]
    lo, hi = tl.split(tl.permute(tl.reshape(acc, (8, 2, 4)), (0, 2, 1)))
    one, two = tl.split(tl.reshape(lo + hi, (8, 2, 2)))
    p, q = tl.split(one + two)
    tl.store(Y + token * M + rows, p + q, mask=rows < M)


def project(x, w):
    import torch

    if not (
        x.is_cuda
        and w.device == x.device
        and x.ndim == 2
        and 0 < len(x) <= 512
        and x.shape[1] == w.shape[1]
        and w.ndim == 2
        and w.is_contiguous()
        and x.dtype == w.dtype == torch.bfloat16
        and w.shape[1] in (768, 1536, 3072)
    ):
        raise ValueError("Unsupported ordered projection")
    out = torch.empty((len(x), len(w)), device=x.device, dtype=torch.float32)
    ordered_mv[(triton.cdiv(len(w), 8), len(x))](
        x.contiguous().view(torch.uint16),
        w.view(torch.uint16),
        out,
        len(w),
        w.shape[1],
        num_warps=1,
        num_stages=1,
        enable_fp_fusion=False,
    )
    return out.to(torch.bfloat16)
