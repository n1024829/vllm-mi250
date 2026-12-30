"""One-row Nano experiment. Schedule each existing ordered panel independently."""

import torch
import triton
import triton.language as tl

from vllm_cdna2.kernels.common.mxfp4.weights import _weights
from vllm_cdna2.models.mistral5_nano.ordered_panel import _add16, panel_sizes

# (output width, input width) and number of signed products per target step.
SITES = {(4096, 3072): 36, (3072, 4096): 36, (12288, 3072): 4, (3072, 12288): 4}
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


def geometry(n, k):
    if (n, k) not in SITES:
        raise ValueError("Unsupported Nano panel shape")
    sizes = panel_sizes(k)
    prefix = len(sizes) - 2
    tail = sizes[-1]
    if sizes != (320,) * prefix + (tail, tail) or tail % 32 or sum(sizes) != k:
        raise ValueError("Unexpected Nano panel boundaries")
    return prefix, tail


def launch(x, w, codes, out, *, mode):
    """Use only the validated signed matrix and codes from the existing Nano projector."""
    if (
        mode != "trunc_signed"
        or w.ndim != 2
        or x.shape != (1, w.shape[1])
        or out.shape != (1, w.shape[0])
        or codes.shape != (w.shape[0], w.shape[1] // 32)
        or x.dtype != torch.bfloat16
        or w.dtype != torch.uint8
        or codes.dtype != torch.uint8
        or out.dtype not in (torch.float32, torch.bfloat16)
        or not x.is_cuda
        or any(t.device != x.device or not t.is_contiguous() for t in (x, w, codes, out))
    ):
        raise ValueError("Expected one Nano row and a validated signed projection")
    n, k = w.shape
    prefix, tail = geometry(n, k)
    count = prefix + 2
    scratch = torch.empty((count, n), dtype=torch.float32, device=x.device)
    parts = _partials[(n // 16, count)](x, w, codes, scratch, n, k, prefix, tail, **OPTIONS)
    fold = _fold[(n // 64,)](scratch, out, n, count, **OPTIONS)
    return parts, fold
