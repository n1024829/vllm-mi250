"""Diagnostic packed-decoder probes for Nano MXFP4 qualification only."""

import triton
import triton.language as tl

from vllm_cdna2.models.mistral5.mistral5_ops import _weights

OPTS = dict(num_warps=1, num_stages=1, enable_fp_fusion=False)


@triton.jit
def _decode_words(
    W,
    S,
    Out,
    K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """Materialise row-major decoded BF16 words for one complete K block."""
    tl.static_assert(K % BK == 0 and BK % 32 == 0)
    chunk = tl.program_id(0)
    block = tl.program_id(1)
    rows = block * BN + tl.arange(0, BN)[:, None]
    start = chunk * BK
    w = _weights(W, S, rows, start, K, BN, BK, "packed")
    tl.store(Out + rows * K + start + tl.arange(0, BK)[None, :], w)


def decode_words(w, s, bk):
    """Return decoded BF16 words for row-major packed weights and scales."""
    import torch

    if (
        not isinstance(w, torch.Tensor)
        or not isinstance(s, torch.Tensor)
        or w.dtype != torch.uint8
        or s.dtype != torch.uint8
        or w.ndim != 2
        or s.ndim != 2
        or w.device != s.device
        or w.shape[0] % 16
        or not w.is_contiguous()
        or not s.is_contiguous()
        or s.shape != (w.shape[0], w.shape[1] // 16)
        or bk not in (32, 128)
        or (w.shape[1] * 2) % bk
    ):
        raise ValueError("Expected complete 16-row packed MXFP4 decode operands")
    k = w.shape[1] * 2
    out = torch.empty((w.shape[0], k), dtype=torch.bfloat16, device=w.device)
    _decode_words[(k // bk, w.shape[0] // 16)](w, s, out, k, 16, bk, **OPTS)
    return out
