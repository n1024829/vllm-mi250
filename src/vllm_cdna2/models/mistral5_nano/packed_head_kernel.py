"""Serial FP32 vocabulary reduction from the 2×32 layout study."""

import torch
import triton
import triton.language as tl

from vllm_cdna2.models.mistral5_nano.packed_head import BLOCK, ROWS, WIDTH


@triton.jit
def _head(X, W, Y, K: tl.constexpr, BLOCK: tl.constexpr, READS: tl.constexpr):
    tl.static_assert(K % READS == 0)
    first = tl.program_id(0) * BLOCK
    rows = tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0.0, tl.float32)
    for i in range(K // READS):
        xs = ()
        ws = ()
        for j in tl.static_range(READS):
            col = i * READS + j
            xs += (tl.load(X + col),)
            ws += (tl.load(W + first * K + col * BLOCK + rows),)
        for j in tl.static_range(READS):
            x = (xs[j].to(tl.uint32) << 16).to(tl.float32, bitcast=True)
            w = (ws[j].to(tl.uint32) << 16).to(tl.float32, bitcast=True)
            acc = tl.fma(w, x, acc)
    tl.store(Y + first + rows, acc)


def project(hidden, packed):
    result = torch.empty((1, ROWS), dtype=torch.float32, device=hidden.device)
    kernel = _head[(ROWS // BLOCK,)](
        hidden.view(torch.uint16),
        packed.view(torch.uint16),
        result,
        WIDTH,
        BLOCK,
        32,
        num_warps=1,
        num_stages=1,
        enable_fp_fusion=False,
        allow_flush_denorm=False,
    )
    if kernel.n_spills:
        raise RuntimeError("Unexpected packed Nano head spills")
    return result
