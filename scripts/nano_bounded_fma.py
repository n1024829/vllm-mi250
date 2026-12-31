"""Isolated Nano QKV experiment. The installed projection remains unmodified."""

import triton
import triton.language as tl


@triton.jit
def _outside(bits):
    magnitude = bits.to(tl.int32) & 0x7FFF
    # Signed zeros, or finite magnitudes in [2**-56, 2**56].
    return (magnitude != 0) & ((magnitude < 0x2380) | (magnitude > 0x5B80))


@triton.jit
def _reject(Words, Flag, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    bad = tl.max(_outside(tl.load(Words + idx)).to(tl.int32), axis=0)
    if bad:
        tl.atomic_or(Flag, 1)


def project(x, weight, *, guarded):
    """Return raw FP32, whether contraction ran and the compiled projection.

    Each nonzero BF16 operand has at most eight significant bits and is
    an integer multiple of 2**-63 in the accepted range. Products have at
    most 16 significant bits, are multiples of 2**-126, and are bounded
    by 2**112. Thus every product is exact in FP32 before the add.
    Even 3,072 maximum products sum below 2**124. The lane order and final
    tree are unchanged. Recheck both operands on every call, including
    the host decision in component timings. Requires stable input storage.
    """
    import torch

    from vllm_cdna2.models.mistral5_nano.ordered_mv import ordered_mv_qkv

    if (
        type(guarded) is not bool
        or not x.is_cuda
        or weight.device != x.device
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or x.ndim != 2
        or weight.ndim != 2
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or not 17 <= len(x) <= 512
        or len(weight) not in (3072, 4608, 9216)
        or x.shape[1] != 3072
        or weight.shape[1] != 3072
    ):
        raise ValueError("Expected contiguous Nano BF16 QKV prefill matrices")
    with torch.cuda.device(x.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("The host range decision requires eager prefill")
        a, b = x.view(torch.uint16), weight.view(torch.uint16)
        fused = False
        if guarded:
            flag = torch.zeros(1, device=x.device, dtype=torch.int32)
            for operand in (a, b):
                # K=3072 guarantees complete blocks, including the final row.
                _reject[(operand.numel() // 1024,)](operand, flag, 1024, num_warps=4)
            fused = flag.item() == 0
        y = torch.empty((len(x), len(weight)), device=x.device, dtype=torch.float32)
        grid = (len(weight) // 16, triton.cdiv(len(x), 16))
        kernel = ordered_mv_qkv[grid](
            a, b, y, len(weight), len(x), 3072, 16, num_warps=4, num_stages=2, enable_fp_fusion=fused
        )
        return y, fused, kernel
