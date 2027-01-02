# SPDX-License-Identifier: Apache-2.0
"""Ordered signed MXFP8 projections for single-request Nano prefill."""

import torch
import triton
import triton.language as tl

from vllm_cdna2.kernels.common.mxfp4.weights import _weights
from vllm_cdna2.models.mistral5_nano.ordered_panel import panel_sizes
from vllm_cdna2.models.mistral5_nano.short_graph import PANEL_SITES, _panel_plan

SHAPES = tuple(PANEL_SITES)
PLANS = ((8, 16), (16, 16), (16, 32))
OPTIONS = dict(num_warps=1, num_stages=1, enable_fp_fusion=False)


@triton.jit
def _pack(W, S, Out, N: tl.constexpr, K: tl.constexpr):
    rows = tl.program_id(0) * 64 + tl.arange(0, 64)
    start = tl.program_id(1) * 32
    w = _weights(W, S, rows[:, None], start, K, 64, 32, "trunc_signed")
    col = start + tl.arange(0, 32)
    # Keep four adjacent K elements in each vector, coalesce adjacent outputs.
    dst = (col[None, :] // 4 * N + rows[:, None]) * 4 + col[None, :] % 4
    tl.store(Out + dst, w)


@triton.jit
def _four(v, B: tl.constexpr):
    evens, odds = tl.split(tl.reshape(v, (B, 2, 2)))
    a, c = tl.split(evens)
    b, d = tl.split(odds)
    return a, b, c, d


@triton.jit
def _panels(
    A,
    W,
    Out,
    T,
    N: tl.constexpr,
    K: tl.constexpr,
    PREFIX: tl.constexpr,
    TAIL: tl.constexpr,
    BT: tl.constexpr,
    BN: tl.constexpr,
):
    tokens = tl.program_id(0) * BT + tl.arange(0, BT)
    rows = tl.program_id(1) * BN + tl.arange(0, BN)
    lane = tl.arange(0, 4)
    part = tl.full((BT, BN), 0.0, tl.float32)
    total = tl.full((BT, BN), 0.0, tl.float32)
    for start in range(0, K, 16):
        for j in tl.static_range(4):
            group = start // 4 + j
            x = tl.load(
                A + (group * T + tokens[:, None]) * 4 + lane[None, :],
                mask=tokens[:, None] < T,
                other=0.0,
            )
            w = tl.load(W + (group * N + rows[:, None]) * 4 + lane[None, :])
            u, v, y, z = _four(x.to(tl.float32), BT)
            a, b, c, d = _four(w.to(tl.float32), BN)
            part = part + a[None, :] * u[:, None]
            part = part + b[None, :] * v[:, None]
            part = part + c[None, :] * y[:, None]
            part = part + d[None, :] * z[:, None]
        # All panel lengths are multiples of 32. The original operands and
        # addition order, including the final add at each boundary, are unchanged.
        pos = start + 16
        flush = tl.where(pos <= PREFIX, pos % 320 == 0, (pos - PREFIX) % TAIL == 0)
        total = tl.where(flush, total + part, total)
        part = tl.where(flush, 0.0, part)
    tl.store(Out + tokens[:, None] * N + rows[None, :], total, mask=tokens[:, None] < T)


def launch(x, w, codes, out, plan):
    """Use only the original MXLinear trunc_signed pair after input preparation."""
    if not (
        plan in PLANS
        and x.is_cuda
        and x.ndim == w.ndim == 2
        and 384 <= len(x) <= 512
        and tuple(w.shape) in SHAPES
        and x.shape[1] == w.shape[1]
        and tuple(codes.shape) == (len(w), x.shape[1] // 32)
        and out.shape == (len(x), len(w))
        and x.dtype == torch.bfloat16
        and w.dtype == codes.dtype == torch.uint8
        and out.dtype in (torch.float32, torch.bfloat16)
        and all(t.device == x.device and t.is_contiguous() for t in (x, w, codes, out))
    ):
        raise ValueError("Invalid signed Nano prefill panel")
    n, k = w.shape
    bt, bn = plan
    sizes = panel_sizes(k)
    tail = sizes[-1]
    prefix = k - tail * (2 if sizes[-2] == tail else 1)
    packed = x.new_empty((k // 4, n, 4))
    weights = _pack[(n // 64, k // 32)](w, codes, packed, n, k, **OPTIONS)
    inputs = x.view(len(x), k // 4, 4).transpose(0, 1).contiguous()
    kernel = _panels[(triton.cdiv(len(x), bt), n // bn)](
        inputs, packed, out, len(x), n, k, prefix, tail, bt, bn, **OPTIONS
    )
    return weights, kernel


def _projector(shape, addresses):
    def project(x, weight, codes, ids, out, mode):
        if (
            mode != "trunc_signed"
            or ids is not codes
            or weight.shape != shape
            or (weight.data_ptr(), codes.data_ptr()) != addresses
        ):
            raise RuntimeError("Unexpected Nano signed prefill binding")
        launch(x, weight, codes, out, (16, 16))

    return project


def bind(values):
    """Pin each dense role to the loaded pair without retaining any scratch."""
    from vllm_cdna2.models.mistral5_nano.weights import MX

    projectors = {}
    seen = set()
    for name, shape in _panel_plan():
        item = values.get(name + ".weight")
        n, k = shape
        if (
            not isinstance(item, MX)
            or item.variant != "trunc_signed"
            or item.raw.shape != shape
            or item.codes.shape != (n, k // 32)
            or item.raw.device != item.codes.device
            or not all(
                t.is_cuda and t.is_contiguous() and t.dtype == torch.uint8 for t in (item.raw, item.codes)
            )
        ):
            raise ValueError(f"Invalid Nano signed prefill pair for {name}")
        pair = item.raw.data_ptr(), item.codes.data_ptr()
        if pair[0] == pair[1] or seen.intersection(pair):
            raise ValueError("Aliased Nano signed prefill pair")
        seen.update(pair)
        projectors[name] = _projector(shape, pair)
    return projectors
