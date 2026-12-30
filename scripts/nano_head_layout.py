"""One-row Nano vocabulary study. Each wave reads adjacent BF16 outputs."""

import triton
import triton.language as tl

ROWS = 262144
WIDTH = 3072
OPTIONS = dict(num_warps=1, num_stages=1, enable_fp_fusion=False, allow_flush_denorm=False)


def tile(outputs):
    if type(outputs) is not int or outputs not in (1, 2):
        raise ValueError("Expected one or two logits per lane")
    return 64 * outputs


def arrange(weight, outputs):
    """Retain the input and make a distinct [block, column, output] copy."""
    import torch

    block = tile(outputs)
    if not (
        weight.dtype == torch.bfloat16
        and weight.is_contiguous()
        and weight.ndim == 2
        and weight.shape[1] == WIDTH
        and weight.shape[0] > 0
        and weight.shape[0] % block == 0
    ):
        raise ValueError("Expected complete contiguous BF16 vocabulary blocks")
    return weight.detach().view(-1, block, WIDTH).transpose(1, 2).contiguous()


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


def launch(x, packed, outputs, reads):
    import torch

    block = tile(outputs)
    if not (
        type(reads) is int
        and reads in (16, 32)
        and x.shape == (1, WIDTH)
        and x.is_cuda
        and packed.device == x.device
        and x.dtype == packed.dtype == torch.bfloat16
        and x.is_contiguous()
        and packed.is_contiguous()
        and packed.shape == (ROWS // block, WIDTH, block)
        and x.data_ptr() % 16 == packed.data_ptr() % 16 == 0
    ):
        raise ValueError("Expected a single aligned BF16 row, packed Nano head and 16 or 32 reads")
    out = torch.empty((1, ROWS), dtype=torch.float32, device=x.device)
    compiled = _head[(ROWS // block,)](
        x.view(torch.uint16), packed.view(torch.uint16), out, WIDTH, block, reads, **OPTIONS
    )
    return out, compiled
