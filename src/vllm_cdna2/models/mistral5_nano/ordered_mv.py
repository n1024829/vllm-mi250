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


@triton.jit
def ordered_mv_tiled(X, W, Y, M, T, K: tl.constexpr, BLOCK_T: tl.constexpr):
    # Each wave shares the same 8x8 weight block across several prompt tokens.
    tokens = tl.program_id(1) * BLOCK_T + tl.arange(0, BLOCK_T)
    rows = tl.program_id(0) * 8 + tl.arange(0, 8)
    lane = tl.arange(0, 8)
    acc = tl.full((BLOCK_T, 8, 8), 0.0, tl.float32)
    for i in range(K // 8):
        col = i * 8 + lane
        a = tl.load(X + tokens[:, None] * K + col[None, :], mask=tokens[:, None] < T, other=0)
        w = tl.load(W + rows[:, None] * K + col[None, :], mask=rows[:, None] < M, other=0)
        af = (a.to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        wf = (w.to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        acc = acc + wf[None, :, :] * af[:, None, :]
    # Collapse only independent output axes. Keep the original 8-way reduction tree.
    lo, hi = tl.split(tl.permute(tl.reshape(acc, (BLOCK_T * 8, 2, 4)), (0, 2, 1)))
    one, two = tl.split(tl.reshape(lo + hi, (BLOCK_T * 8, 2, 2)))
    p, q = tl.split(one + two)
    offsets = tokens[:, None] * M + rows[None, :]
    mask = (tokens[:, None] < T) & (rows[None, :] < M)
    tl.store(Y + offsets, tl.reshape(p + q, (BLOCK_T, 8)), mask=mask)


@triton.jit
def _accumulate_pair(a, w, acc, R: tl.constexpr):
    a0, a1 = tl.split(tl.permute(tl.reshape(a, (16, 2, 8)), (0, 2, 1)))
    w0, w1 = tl.split(tl.permute(tl.reshape(w, (R, 2, 8)), (0, 2, 1)))
    acc = acc + a0[:, None, :] * w0[None, :, :]
    return acc + a1[:, None, :] * w1[None, :, :]


@triton.jit
def ordered_mv_qkv(X, W, Y, M, T, K: tl.constexpr, R: tl.constexpr):
    tl.static_assert(K == 3072)
    tl.static_assert(R == 16)
    rows = tl.program_id(0) * R + tl.arange(0, R)
    tokens = tl.program_id(1) * 16 + tl.arange(0, 16)
    acc = tl.full((16, R, 8), 0.0, tl.float32)
    # Load 32 columns together, then restore each original group of eight
    # before adding it to the eight FP32 lanes. Never fuse multiply and add.
    for i in range(K // 32):
        col = i * 32 + tl.arange(0, 32)
        x = tl.load(X + tokens[:, None] * K + col[None, :], tokens[:, None] < T, other=0)
        w = tl.load(W + rows[:, None] * K + col[None, :], rows[:, None] < M, other=0)
        a = (x.to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        b = (w.to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        a0, a1 = tl.split(tl.permute(tl.reshape(a, (16, 2, 16)), (0, 2, 1)))
        b0, b1 = tl.split(tl.permute(tl.reshape(b, (R, 2, 16)), (0, 2, 1)))
        acc = _accumulate_pair(a0, b0, acc, R)
        acc = _accumulate_pair(a1, b1, acc, R)
    lo, hi = tl.split(tl.permute(tl.reshape(acc, (16 * R, 2, 4)), (0, 2, 1)))
    one, two = tl.split(tl.reshape(lo + hi, (16 * R, 2, 2)))
    p, q = tl.split(one + two)
    offsets = tokens[:, None] * M + rows[None, :]
    tl.store(Y + offsets, tl.reshape(p + q, (16, R)), mask=(tokens[:, None] < T) & (rows[None, :] < M))


def project(x, w, *, tile_tokens=1, qkv=False):
    import torch

    if type(tile_tokens) is not int or tile_tokens not in (1, 2, 4, 8, 16):
        raise ValueError("Invalid ordered projection token tile")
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
    if qkv and (tile_tokens != 16 or len(x) <= 16 or w.shape[1] != 3072 or len(w) not in (3072, 4608, 9216)):
        raise ValueError("Unsupported ordered Nano QKV prefill shape")
    out = torch.empty((len(x), len(w)), device=x.device, dtype=torch.float32)
    args = (x.contiguous().view(torch.uint16), w.view(torch.uint16), out, len(w))
    options = dict(num_warps=1, num_stages=1, enable_fp_fusion=False)
    blocks = triton.cdiv(len(w), 8)
    if qkv:
        grid = (triton.cdiv(len(w), 16), triton.cdiv(len(x), 16))
        ordered_mv_qkv[grid](*args, len(x), 3072, 16, num_warps=4, num_stages=2, enable_fp_fusion=False)
    elif tile_tokens > 1 and len(x) > 16:
        grid = (blocks, triton.cdiv(len(x), tile_tokens))
        ordered_mv_tiled[grid](*args, len(x), w.shape[1], tile_tokens, **options)
    else:
        ordered_mv[(blocks, len(x))](*args, w.shape[1], **options)
    return out.to(torch.bfloat16)
