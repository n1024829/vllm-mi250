"""Experimental single-token Nano GDP projection. Imported only by the diagnostic."""

import triton
import triton.language as tl


@triton.jit
def parallel_mv(X, W, Y):
    # One gfx90a wave per output. Each lane owns four independent sums.
    row = tl.program_id(0)
    cols = tl.arange(0, 256)
    acc = tl.full((256,), 0.0, tl.float32)
    for i in range(12):
        k = i * 256 + cols
        a = tl.load(X + k)
        b = tl.load(W + row * 3072 + k)
        af = (a.to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        bf = (b.to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        acc = acc + af * bf
    # Specify the same tree on the CPU, in the interpreter and on device.
    for j in tl.static_range(8):
        even, odd = tl.split(tl.reshape(acc, (128 >> j, 2)))
        acc = even + odd
    tl.store(Y + row, tl.sum(acc, axis=0))


def project_fp32(x, weight, *, parallel):
    """Expose the accumulator before the common BF16 rounding step."""
    import torch

    from vllm_cdna2.models.mistral5_nano.ordered_mv import ordered_mv

    if not (
        type(parallel) is bool
        and x.shape == (1, 3072)
        and weight.ndim == 2
        and weight.shape[1] == 3072
        and len(weight) in (3072, 9216, 4608)
        and x.is_cuda
        and x.device == weight.device
        and x.dtype == weight.dtype == torch.bfloat16
        and weight.is_contiguous()
    ):
        raise ValueError("Expected one Nano GDP decode row and an unscaled Q, K or V weight")
    out = torch.empty((1, len(weight)), dtype=torch.float32, device=x.device)
    args = x.contiguous().view(torch.uint16), weight.view(torch.uint16), out
    opts = dict(num_warps=1, num_stages=1, enable_fp_fusion=False)
    if parallel:
        parallel_mv[(len(weight),)](*args, **opts)
    else:
        ordered_mv[(len(weight) // 8, 1)](*args, len(weight), 3072, **opts)
    return out
