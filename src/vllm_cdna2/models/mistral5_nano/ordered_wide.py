"""Experimental Nano residual read and optional preceding write. No model selection."""

import torch
import triton
import triton.language as tl

from vllm_cdna2.models.mistral5_nano.ordered_device import OPTS, _rms_scale


@triton.jit
def _prepare(
    X,
    Gain,
    U,
    Writer,
    Updated,
    Rounded,
    ROW: tl.constexpr,
    STREAM: tl.constexpr,
    WRITE: tl.constexpr,
    B: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * B + tl.arange(0, B)
    if WRITE:
        update = tl.load(U + row * 3072 + col).to(tl.float32)
    total = tl.full((B,), 0.0, tl.float32)
    for i in tl.static_range(3):
        value = tl.load(X + row * ROW + i * STREAM + col).to(tl.float32)
        if WRITE:
            keep = tl.load(Writer + 3 + i)
            add = tl.load(Writer + i)
            stored = (value * keep + update * add).to(tl.bfloat16)
            tl.store(Updated + (3 * row + i) * 3072 + col, stored)
            value = stored.to(tl.float32)
        term = value * tl.load(Gain + i).to(tl.float32)
        if i == 0:
            total = term
        else:
            total = total + term
    tl.store(Rounded + row * 3072 + col, total.to(tl.bfloat16))


@triton.jit
def _apply(X, Scale, Weight, Y, B: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * B + tl.arange(0, B)
    offset = row * 3072 + col
    x = tl.load(X + offset).to(tl.float32)
    scaled = x * tl.load(Scale + row)
    y = scaled * tl.load(Weight + col).to(tl.float32)
    tl.store(Y + offset, y.to(tl.bfloat16))


def wide(streams, gain, weight, *, update=None, writer=None):
    """Return optional committed BF16 streams and the next normalized BF16 read."""
    rows = len(streams)
    write = update is not None
    if (
        not streams.is_cuda
        or streams.dtype != torch.bfloat16
        or not 1 <= rows <= 4
        or streams.shape != (rows, 3, 3072)
        or streams.stride(-1) != 1
        or gain.shape != (3,)
        or gain.dtype != torch.bfloat16
        or weight.shape != (3072,)
        or weight.dtype not in (torch.float32, torch.bfloat16)
        or write != (writer is not None)
    ):
        raise ValueError("Invalid Nano residual layout")
    tensors = [gain, weight]
    if write:
        if (
            writer.shape != (2, 3)
            or writer.dtype != torch.float32
            or update.shape != (rows, 3072)
            or update.dtype not in (torch.float32, torch.bfloat16)
        ):
            raise ValueError("Invalid Nano residual writer")
        tensors.extend((update, writer))
    if any(t.device != streams.device or not t.is_contiguous() for t in tensors):
        raise ValueError("Expected contiguous residual parameters on one device")

    rounded = streams.new_empty((rows, 3072))
    updated = streams.new_empty(streams.shape) if write else None
    scale = streams.new_empty((rows,), dtype=torch.float32)
    output = torch.empty_like(rounded)
    grid = (rows, 12)
    _prepare[grid](
        streams,
        gain,
        update,
        writer,
        updated,
        rounded,
        streams.stride(0),
        streams.stride(1),
        write,
        256,
        **OPTS,
    )
    # Preserve the 512-column chunks, eight-lane order and FP64 reciprocal.
    _rms_scale[(rows,)](rounded, scale, 3072, 1.0e-5, **OPTS)
    _apply[grid](rounded, scale, weight, output, 256, **OPTS)
    return updated, output
