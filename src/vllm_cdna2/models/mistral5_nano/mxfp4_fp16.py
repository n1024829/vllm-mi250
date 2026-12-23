"""Opt-in FP16 arithmetic for Mistral 5 Nano MXFP4 routed experts.

The layout, packed weights, publisher E8M0 scales and output dtype stay
unchanged. E2M1 weights decode exactly to FP16 operands, including both zero
signs. The per-32-group scale stays FP32 so the full E8M0 exponent range
survives. Each K group is accumulated with FP16 operands and an FP32
accumulator (Mini's packed NVFP4 recipe), then scaled and added in ascending
K order. The result is rounded once to BF16.

No model or plugin dispatch is changed here. The caller supplies aligned
routing and selects this projector through the shared arithmetic flags.
"""

import os

import triton
import triton.language as tl

from vllm_cdna2.kernels.common.nvfp4.packed_ops import _e2m1
from vllm_cdna2.models.mistral5_nano.mxfp4_fp16_cpu import BM, BN, reference, validate

OPTIONS = dict(num_warps=2, num_stages=1, enable_fp_fusion=False)


@triton.jit
def _scale_fp32(raw):
    u = raw.to(tl.int32)
    power = (u << 23).to(tl.float32, bitcast=True)
    value = tl.where(u == 0, tl.full((), 2.0**-127, tl.float32), power)
    return tl.where(u == 255, float("nan"), value)


@triton.jit
def _grouped_fp16(
    A,
    W,
    S,
    Slots,
    Owners,
    End,
    Out,
    R,
    E: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    REPEAT: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    tl.static_assert(BM == 16 and BN == 32 and K % 32 == 0)
    block = tl.program_id(0).to(tl.int64)
    end = tl.load(End).to(tl.int64)
    if block * BM >= end:
        return
    expert = tl.load(Owners + block).to(tl.int64)
    if (expert < 0) | (expert >= E):
        return
    r = block * BM + tl.arange(0, BM)
    slot = tl.load(Slots + r).to(tl.int64)
    valid = (slot >= 0) & (slot < R) & (r < end)
    src = slot // REPEAT
    n = tl.program_id(1).to(tl.int64) * BN + tl.arange(0, BN)
    row = expert * N + n
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for start in range(0, K, 32):
        a = tl.load(
            A + src[:, None] * K + start + tl.arange(0, 32)[None, :],
            valid[:, None],
            other=0.0,
        ).to(tl.float16)
        raw = tl.load(W + row[:, None] * (K // 2) + start // 2 + tl.arange(0, 16)[None, :])
        weight = _e2m1(raw, BN, 32, False).to(tl.float16)
        scale = _scale_fp32(tl.load(S + row * (K // 32) + start // 32))
        partial = tl.dot(
            a,
            tl.trans(weight),
            tl.full((BM, BN), 0.0, tl.float32),
            out_dtype=tl.float32,
        )
        acc += partial * scale[None, :]
    tl.store(Out + slot[:, None] * N + n[None, :], acc.to(tl.bfloat16), valid[:, None])


def projector(*, base=None, dispatch=None):
    """Wrap ``base`` (default ``mistral5_launch.project``) with FP16 experts."""
    from vllm_cdna2.models.mistral5 import mistral5_launch as launch

    fallback = base or launch.project

    def project(x, w, s, ids, out, mode, *, repeat=1, routing=None):
        if mode != "packed":
            return fallback(x, w, s, ids, out, mode, repeat=repeat, routing=routing)
        import torch

        _rows, k, n, e, out_rows = validate(x, w, s, out, repeat, routing)
        if (
            not isinstance(ids, torch.Tensor)
            or ids.dtype != torch.int32
            or ids.device != x.device
            or not ids.is_contiguous()
            or tuple(ids.shape) != (out_rows // 10, 10)
            or ids.numel() != out_rows
        ):
            raise ValueError("Mismatched route IDs")
        if dispatch is not None:
            dispatch[("fp16", repeat)] = dispatch.get(("fp16", repeat), 0) + 1
        slots, owners, end = routing
        if x.device.type == "cpu" and os.environ.get("TRITON_INTERPRET") != "1":
            reference(x, w, s, out, routing, repeat)
            return
        grid = (owners.numel(), n // BN)
        _grouped_fp16[grid](
            x,
            w,
            s,
            slots,
            owners,
            end,
            out,
            out_rows,
            E=e,
            K=k,
            N=n,
            REPEAT=repeat,
            BM=BM,
            BN=BN,
            **OPTIONS,
        )

    return project
