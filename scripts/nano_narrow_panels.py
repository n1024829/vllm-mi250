"""One-row diagnostic for Nano K, V and index queries on the signed MXFP8 path."""

import torch

from scripts.nano_parallel_panels import OPTIONS, _fold, _partials
from vllm_cdna2.models.mistral5_nano.ordered_panel import panel_sizes

# K and V each have 256 outputs. The index query uses its own normalized input.
SITES = {(256, 3072): 16, (512, 3072): 8}


def geometry(n, k):
    if (n, k) not in SITES or panel_sizes(k) != (320,) * 8 + (256, 256):
        raise ValueError("Unexpected Nano attention panel shape")
    return 8, 256


def launch(x, w, codes, out, *, mode):
    """Reuse the original two launches after independent activation preparation."""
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
        raise ValueError("Expected one prepared Nano row and signed attention weights")
    n, k = w.shape
    prefix, tail = geometry(n, k)
    count = prefix + 2
    scratch = torch.empty((count, n), dtype=torch.float32, device=x.device)
    parts = _partials[(n // 16, count)](x, w, codes, scratch, n, k, prefix, tail, **OPTIONS)
    fold = _fold[(n // 64,)](scratch, out, n, count, **OPTIONS)
    return parts, fold
