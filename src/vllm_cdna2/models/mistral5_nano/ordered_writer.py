"""Opt-in residual write fusion for the ordered Nano target."""

import triton
import triton.language as tl

from vllm_cdna2.models.mistral5_nano.fusion import WRITERS

DEFAULT = WRITERS["b256w2"]
OPTIONS = DEFAULT.options()


@triton.jit
def residual_write(Streams, Update, Gains, Out, BLOCK: tl.constexpr, EXPANDED: tl.constexpr):
    # One CTA shares its update across all three residual streams.
    row = tl.program_id(0).to(tl.int64)
    idx = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    u = tl.load(Update + row * 3072 + idx).to(tl.float32)
    for i in tl.static_range(3):
        at = (3 * row + i) * 3072 + idx
        # At entry to the first layer all three streams share one embedding.
        src = row * 3072 + idx if EXPANDED else at
        x = tl.load(Streams + src).to(tl.float32)
        write = tl.load(Gains + i)
        retain = tl.load(Gains + 3 + i)
        # Both products must round before addition, including at cancellation.
        result = x * retain + u * write
        tl.store(Out + at, result.to(tl.bfloat16))


def launch(streams, update, gains, *, writer=DEFAULT):
    """Use device copies of ordered_fp32.coefficients. No in-place updates."""
    import torch

    if (
        WRITERS.get(writer.name) != writer
        or not streams.is_cuda
        or streams.ndim != 3
        or not len(streams)
        or streams.shape[1:] != (3, 3072)
        or update.shape != (len(streams), 3072)
        or gains.shape != (2, 3)
        or gains.dtype != torch.float32
        or streams.dtype != torch.bfloat16
        or update.dtype not in (torch.bfloat16, torch.float32)
        or not all(t.device == streams.device and t.is_contiguous() for t in (update, gains))
    ):
        raise ValueError("Expected dense Nano rows and prepared writer gains")
    expanded = streams.stride(1) == 0 and streams[:, 0].is_contiguous()
    if not expanded and not streams.is_contiguous():
        raise ValueError("Unsupported residual layout")
    out = torch.empty_like(streams, memory_format=torch.contiguous_format)
    residual_write[(len(streams), 3072 // writer.block)](
        streams, update, gains, out, BLOCK=writer.block, EXPANDED=expanded, **writer.options()
    )
    return out
