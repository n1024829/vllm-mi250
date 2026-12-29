"""One-row Nano experiment. Fold the BF16 projection panels inside fused routing."""

import torch
import triton
import triton.language as tl

from vllm_cdna2.models.mistral5_nano import ordered_router_fused as router
from vllm_cdna2.models.mistral5_nano.ordered_panel import _add16

OPTIONS = router.OPTIONS


@triton.jit
def _parts(X, W, Parts):
    rows = tl.program_id(0) * 16 + tl.arange(0, 16)
    panel = tl.program_id(1)
    # K = 3072. The last two panels split the 512-element remainder equally.
    start = tl.where(panel < 8, 320 * panel, 2560 + 256 * (panel - 8))
    end = start + tl.where(panel < 8, 320, 256)
    partial = tl.full((16,), 0.0, tl.float32)
    for i in range(start, end, 32):
        cols = i + tl.arange(0, 32)
        x = tl.load(X + cols)
        w = tl.load(W + rows[:, None] * 3072 + cols[None, :])
        products = w.to(tl.float32) * x[None, :].to(tl.float32)
        lo, hi = tl.split(tl.permute(tl.reshape(products, (16, 2, 16)), (0, 2, 1)))
        partial = _add16(partial, lo, 16)
        partial = _add16(partial, hi, 16)
    tl.store(Parts + panel * 512 + rows, partial)


@triton.jit
def _finish(Parts, Bias, Gains, Ids, Audit, HIGH: tl.constexpr, LOW: tl.constexpr, POLY: tl.constexpr):
    cols = tl.arange(0, 512)
    scores = tl.full((512,), 0.0, tl.float32)
    for panel in tl.static_range(10):
        scores = scores + tl.load(Parts + panel * 512 + cols)
    if Audit is not None:
        tl.store(Audit + cols, scores)
    router._select(scores, Bias, Gains, Ids, HIGH, LOW, POLY)


def launch(x, weight, bias, *, audit=False):
    """Run only on one ordered TP1 row. Keep partials and logits for parity checks on request."""
    for tensor, shape, dtype in (
        (x, (1, 3072), torch.bfloat16),
        (weight, (512, 3072), torch.bfloat16),
        (bias, (512,), torch.float32),
    ):
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.shape != shape
            or tensor.dtype != dtype
            or not tensor.is_cuda
            or tensor.device != x.device
            or not tensor.is_contiguous()
        ):
            raise ValueError("Expected one contiguous Nano router input, matrix and bias")
    parts = torch.empty((10, 512), device=x.device, dtype=torch.float32)
    logits = torch.empty((1, 512), device=x.device, dtype=torch.float32) if audit else None
    gains = torch.empty((1, 10), device=x.device, dtype=torch.float32)
    ids = torch.empty((1, 10), device=x.device, dtype=torch.int32)
    _parts[(32, 10)](x, weight, parts, **OPTIONS)
    _finish[(1,)](parts, bias, gains, ids, logits, router._HIGH, router._LOW, router._POLY, **OPTIONS)
    if audit:
        return gains, ids, parts, logits
    return gains, ids
