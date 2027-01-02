"""Reproduce the packed BF16 products of the pinned Linux Flash history."""

import torch
from torch.nn import functional as F

PANEL = 1024


def prepare(x, w, scales):
    """Reverse both operands within pairs, leaving each original MX group intact."""
    width = x.shape[1]
    if width not in (1536, 7168) or w.shape[-1] * 2 != width or scales.shape != (*w.shape[:-1], width // 32):
        raise ValueError("Invalid Flash expert panel")
    # The reference visits odd then even columns. Only change the staged copies.
    x = x.unflatten(1, (-1, 2)).flip(-1).flatten(1)
    w = (w << 4) | (w >> 4)
    pad = -width % PANEL
    if pad:
        x = F.pad(x, (0, pad))
        w = F.pad(w, (0, pad // 2))
        scales = F.pad(scales, (0, pad // 32), value=127)
    return x, w, scales


def project(x, w, scales, ids, repeat):
    """Sum serial FP32 panels, including the zero-padded tail, before a single BF16 store."""
    from vllm_cdna2.models.mistral5_nano.ordered_panel import _panels

    x, w, scales = prepare(x, w, scales)
    n = w.shape[1]
    out = x.new_empty((len(ids), n), dtype=torch.float32)
    _panels[(len(ids), n // 16)](
        x,
        w,
        scales,
        ids,
        out,
        x.shape[1],
        n,
        "packed",
        repeat,
        16,
        0,
        PANEL,
        num_warps=1,
        num_stages=1,
        enable_fp_fusion=False,
    )
    return out
