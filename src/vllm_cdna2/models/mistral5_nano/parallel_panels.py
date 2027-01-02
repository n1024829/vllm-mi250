# SPDX-License-Identifier: Apache-2.0
"""Schedule each ordered panel independently for one Nano row or a verification pair."""

import torch
import triton
import triton.language as tl

from vllm_cdna2.kernels.common.mxfp4.weights import _weights
from vllm_cdna2.models.mistral5_nano.ordered_panel import _add16, panel_sizes
from vllm_cdna2.models.mistral5_nano.short_graph import NARROW_SITES
from vllm_cdna2.models.mistral5_nano.short_graph import PANEL_SITES as SITES

OPTIONS = dict(num_warps=1, num_stages=1, enable_fp_fusion=False)


@triton.jit
def _partials(X, W, S, Scratch, N: tl.constexpr, K: tl.constexpr, PREFIX: tl.constexpr, TAIL: tl.constexpr):
    rows = tl.program_id(0) * 16 + tl.arange(0, 16)
    panel = tl.program_id(1)
    # The final two panels divide the remainder equally. Every boundary
    # falls on a group of 32 original weights and one scale code.
    first = tl.where(panel < PREFIX, panel * 320, PREFIX * 320 + (panel - PREFIX) * TAIL)
    width = tl.where(panel < PREFIX, 320, TAIL)
    part = tl.full((16,), 0.0, tl.float32)
    for start in range(first, first + width, 32):
        a = tl.load(X + start + tl.arange(0, 32))
        w = _weights(W, S, rows[:, None], start, K, 16, 32, "trunc_signed")
        products = w.to(tl.float32) * a[None, :].to(tl.float32)
        lo, hi = tl.split(tl.permute(tl.reshape(products, (16, 2, 16)), (0, 2, 1)))
        part = _add16(part, lo, 16)
        part = _add16(part, hi, 16)
    tl.store(Scratch + panel * N + rows, part)


@triton.jit
def _fold(Scratch, Y, N: tl.constexpr, COUNT: tl.constexpr):
    rows = tl.program_id(0) * 64 + tl.arange(0, 64)
    total = tl.full((64,), 0.0, tl.float32)
    # No tree reduction or atomics. Match the panel flushes in _panels.
    for i in tl.static_range(COUNT):
        total = total + tl.load(Scratch + i * N + rows)
    tl.store(Y + rows, total)


@triton.jit
def _pair_partials(
    X, W, S, Scratch, N: tl.constexpr, K: tl.constexpr, PREFIX: tl.constexpr, TAIL: tl.constexpr
):
    token = tl.program_id(2)
    _partials(X + token * K, W, S, Scratch + token * (PREFIX + 2) * N, N, K, PREFIX, TAIL)


@triton.jit
def _pair_fold(Scratch, Y, N: tl.constexpr, COUNT: tl.constexpr):
    token = tl.program_id(1)
    _fold(Scratch + token * COUNT * N, Y + token * N, N, COUNT)


def geometry(n, k):
    if (n, k) not in SITES:
        raise ValueError("Unsupported Nano panel shape")
    sizes = panel_sizes(k)
    prefix = len(sizes) - 2
    tail = sizes[-1]
    if sizes != (320,) * prefix + (tail, tail) or tail % 32 or sum(sizes) != k:
        raise ValueError("Unexpected Nano panel boundaries")
    return prefix, tail


def narrow_geometry(n, k):
    if (n, k) not in NARROW_SITES or panel_sizes(k) != (320,) * 8 + (256, 256):
        raise ValueError("Unexpected Nano attention panel shape")
    return 8, 256


def launch_narrow(x, w, codes, out, *, mode):
    return _launch(x, w, codes, out, mode, narrow_geometry)


def launch(x, w, codes, out, *, mode):
    return _launch(x, w, codes, out, mode, geometry)


def launch_verification(x, w, codes, out, *, mode):
    return _launch(x, w, codes, out, mode, narrow_geometry, rows=2)


def _launch(x, w, codes, out, mode, layout, *, rows=1):
    """Use only the validated signed matrix and codes from the existing Nano projector."""
    if (
        mode != "trunc_signed"
        or w.ndim != 2
        or x.shape != (rows, w.shape[1])
        or out.shape != (rows, w.shape[0])
        or codes.shape != (w.shape[0], w.shape[1] // 32)
        or x.dtype != torch.bfloat16
        or w.dtype != torch.uint8
        or codes.dtype != torch.uint8
        or out.dtype not in (torch.float32, torch.bfloat16)
        or not x.is_cuda
        or any(t.device != x.device or not t.is_contiguous() for t in (x, w, codes, out))
    ):
        raise ValueError("Expected matching Nano rows and a validated signed projection")
    n, k = w.shape
    prefix, tail = layout(n, k)
    count = prefix + 2
    if rows == 2:
        scratch = torch.empty((2, count, n), dtype=torch.float32, device=x.device)
        parts = _pair_partials[(n // 16, count, 2)](x, w, codes, scratch, n, k, prefix, tail, **OPTIONS)
        fold = _pair_fold[(n // 64, 2)](scratch, out, n, count, **OPTIONS)
        return parts, fold
    scratch = torch.empty((count, n), dtype=torch.float32, device=x.device)
    parts = _partials[(n // 16, count)](x, w, codes, scratch, n, k, prefix, tail, **OPTIONS)
    fold = _fold[(n // 64,)](scratch, out, n, count, **OPTIONS)
    return parts, fold
