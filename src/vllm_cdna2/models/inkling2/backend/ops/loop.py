# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Loop message controllers, batched over streams.

A controller blends a fp32 message into a fp32 sublayer input `dest`: from
`h = down(rms([dest, message]))` (bf16), `out = (1 - tanh(forget(h))) * dest +
tanh(gain(h)) * message` in fp32. The output feeds the sublayer's RMSNorm.
"""

import torch
from vllm.triton_utils import tl, tldevice, triton

from vllm_cdna2.runtime import linear_settings


def _num_warps(block: int) -> int:
    return min(max(block // 512, 1), 16)


@triton.jit
def _pair_rms_norm_kernel(
    Dest,
    Message,
    Out,
    stride_dest_s,
    T,
    eps,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    s = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    dest = tl.load(Dest + s * stride_dest_s + t * D + cols, mask, other=0)
    message = tl.load(Message + (s * T + t) * D + cols, mask, other=0)
    dest_rstd = tl.rsqrt(tl.div_rn(tl.sum(dest * dest), D) + eps)
    message_rstd = tl.rsqrt(tl.div_rn(tl.sum(message * message), D) + eps)
    out = Out + (s * T + t) * (2 * D)
    tl.store(out + cols, (dest * dest_rstd).to(Out.dtype.element_ty), mask)
    tl.store(out + D + cols, (message * message_rstd).to(Out.dtype.element_ty), mask)


def pair_rms_norm(dest: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """bf16 `(S, T, 2D)` `[rms(dest), rms(message)]` of fp32 `(S, T, D)`
    inputs, weightless; `dest` may broadcast over streams (stride 0)."""
    num_streams, num_tokens, d = message.shape
    assert dest.shape == message.shape and message.is_contiguous()
    assert dest.stride(1) == d and dest.stride(2) == 1
    assert dest.dtype == message.dtype == torch.float32
    out = message.new_empty((num_streams, num_tokens, 2 * d), dtype=torch.bfloat16)
    if num_tokens:
        _pair_rms_norm_kernel[(num_tokens, num_streams)](
            dest,
            message,
            out,
            dest.stride(0),
            num_tokens,
            1e-6,
            D=d,
            BLOCK=triton.next_power_of_2(d),
            num_warps=_num_warps(triton.next_power_of_2(d)),
            enable_fp_fusion=False,
        )
    return out


@triton.jit
def _blend_rms_norm_kernel(
    Dest,
    Message,
    GainForget,
    NormW,
    Out,
    stride_dest_s,
    stride_w_s,
    T,
    norm_eps,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    s = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    row = s * T + t
    dest = tl.load(Dest + s * stride_dest_s + t * D + cols, mask, other=0)
    message = tl.load(Message + row * D + cols, mask, other=0)
    gain = tldevice.tanh(tl.load(GainForget + row * (2 * D) + cols, mask, other=0))
    forget = tldevice.tanh(
        tl.load(GainForget + row * (2 * D) + D + cols, mask, other=0)
    )
    x = (1.0 - forget) * dest + gain * message
    rstd = tl.rsqrt(tl.div_rn(tl.sum(x * x), D) + norm_eps)
    y = x * rstd
    y = y * tl.load(NormW + s * stride_w_s + cols, mask, other=0).to(tl.float32)
    tl.store(Out + row * D + cols, y.to(Out.dtype.element_ty), mask)


def blend_rms_norm(
    dest: torch.Tensor,
    message: torch.Tensor,
    gain_forget: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
) -> torch.Tensor:
    """bf16 `(S, T, D)` RMSNorm of the controller output.

    `dest` and `norm_weight` may broadcast over streams. `gain_forget` is
    fp32 `(S, T, 2D)` in `[gain, forget]` order.
    """
    num_streams, num_tokens, d = message.shape
    assert dest.shape == message.shape and message.is_contiguous()
    assert dest.stride(1) == d and dest.stride(2) == 1
    assert gain_forget.shape == (num_streams, num_tokens, 2 * d)
    assert gain_forget.is_contiguous() and gain_forget.dtype == torch.float32
    assert norm_weight.shape == (num_streams, d) and norm_weight.stride(1) == 1
    out = message.new_empty((num_streams, num_tokens, d), dtype=torch.bfloat16)
    if num_tokens:
        _blend_rms_norm_kernel[(num_tokens, num_streams)](
            dest,
            message,
            gain_forget,
            norm_weight,
            out,
            dest.stride(0),
            norm_weight.stride(0),
            num_tokens,
            norm_eps,
            D=d,
            BLOCK=triton.next_power_of_2(d),
            num_warps=_num_warps(triton.next_power_of_2(d)),
            enable_fp_fusion=False,
        )
    return out


@triton.jit
def _grouped_linear_kernel(
    X,
    W,
    Y,
    T,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    stream = tl.program_id(0).to(tl.int64)
    rows = (tl.program_id(1) * BM + tl.arange(0, BM)).to(tl.int64)
    cols = (tl.program_id(2) * BN + tl.arange(0, BN)).to(tl.int64)
    k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for start in range(0, K, BK):
        ks = start + k
        a = tl.load(
            X + stream * T * K + rows[:, None] * K + ks[None, :],
            (rows[:, None] < T) & (ks[None, :] < K),
            other=0,
        )
        b = tl.load(
            W + stream * N * K + cols[None, :] * K + ks[:, None],
            (cols[None, :] < N) & (ks[:, None] < K),
            other=0,
        )
        acc = tl.dot(a, b, acc)
    tl.store(
        Y + stream * T * N + rows[:, None] * N + cols[None, :],
        acc.to(Y.dtype.element_ty),
        (rows[:, None] < T) & (cols[None, :] < N),
    )


def grouped_linear(
    x: torch.Tensor, weight: torch.Tensor, out_dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """`x[s] @ weight[s].T` for bf16 `(S, T, K)` and `(S, N, K)`."""
    streams, tokens, k = x.shape
    assert weight.shape[0] == streams and weight.shape[2] == k
    assert x.is_contiguous() and weight.is_contiguous()
    assert x.dtype == weight.dtype == torch.bfloat16
    n = weight.shape[1]
    out = torch.empty((streams, tokens, n), dtype=out_dtype, device=x.device)
    if tokens:
        bm = 16 if tokens <= 128 else 32
        bn = 32 if n <= 64 else 64
        warps = 4
        if tokens == 1:
            bn, warps, _ = linear_settings().get((streams, n, k), (bn, warps, False))
        _grouped_linear_kernel[(streams, triton.cdiv(tokens, bm), triton.cdiv(n, bn))](
            x,
            weight,
            out,
            tokens,
            N=n,
            K=k,
            BM=bm,
            BN=bn,
            BK=64,
            num_warps=warps,
            num_stages=1,
            enable_fp_fusion=False,
        )
    return out
