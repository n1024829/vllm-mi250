"""Tiled BF16-load/FP32-accumulate Nano vocabulary projection for gfx90a."""

import torch
import triton
import triton.language as tl

OPTIONS = dict(num_warps=1, num_stages=1, enable_fp_fusion=False)
BLOCK_N = 8
BLOCK_K = 8
BLOCK_M = 4


@triton.jit
def _project(W, X, Y, V, K, M, BN: tl.constexpr, BK: tl.constexpr, BM: tl.constexpr):
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    m = tl.program_id(1) * BM + tl.arange(0, BM)
    lane = tl.arange(0, BK)
    acc = tl.zeros((BM, BN, BK), dtype=tl.float32)
    for start in range(0, K, BK):
        k = start + lane
        valid_k = k < K
        x = tl.load(
            X + m[:, None] * K + k[None, :],
            mask=(m[:, None] < M) & valid_k[None, :],
            other=0.0,
        )
        w = tl.load(
            W + n[:, None] * K + k[None, :],
            mask=(n[:, None] < V) & valid_k[None, :],
            other=0.0,
        ).to(tl.float32)
        acc = acc + w[None, :, :] * x[:, None, :]
    flat = tl.reshape(acc, (BM * BN, 2, 4))
    low, high = tl.split(tl.permute(flat, (0, 2, 1)))
    pair = tl.reshape(low + high, (BM * BN, 2, 2))
    left, right = tl.split(pair)
    two = left + right
    first, second = tl.split(two)
    out = tl.reshape(first + second, (BM, BN))
    tl.store(
        Y + m[:, None] * V + n[None, :],
        out,
        mask=(m[:, None] < M) & (n[None, :] < V),
    )


def project(hidden_states, weight):
    if not (
        isinstance(hidden_states, torch.Tensor)
        and isinstance(weight, torch.Tensor)
        and hidden_states.is_cuda
        and weight.is_cuda
        and hidden_states.device == weight.device
        and hidden_states.ndim == 2
        and weight.ndim == 2
        and 1 <= hidden_states.shape[0] <= 512
        and hidden_states.shape[1] == weight.shape[1]
        and weight.shape[0] > 0
        and hidden_states.shape[1] > 0
        and hidden_states.dtype in (torch.bfloat16, torch.float32)
        and weight.dtype == torch.bfloat16
        and hidden_states.is_contiguous()
        and weight.is_contiguous()
    ):
        raise ValueError("Expected contiguous CUDA BF16 Nano head and hidden states")
    rows, width = hidden_states.shape
    vocab = weight.shape[0]
    x = hidden_states.float().contiguous()
    out = torch.empty((rows, vocab), dtype=torch.float32, device=hidden_states.device)
    for start in range(0, rows, BLOCK_M):
        count = min(BLOCK_M, rows - start)
        block_m = 1 if count == 1 else 2 if count == 2 else BLOCK_M
        _project[(triton.cdiv(vocab, BLOCK_N), 1)](
            weight,
            x[start : start + count],
            out[start : start + count],
            vocab,
            width,
            count,
            BN=BLOCK_N,
            BK=BLOCK_K,
            BM=block_m,
            **OPTIONS,
        )
    return out
