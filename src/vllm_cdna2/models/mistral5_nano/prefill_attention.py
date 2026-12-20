"""Bounded FP32 scratch for multi-query ordered Nano attention."""

import torch
import triton
import triton.language as tl

from vllm_cdna2.models.mistral5_nano.candidate import locations
from vllm_cdna2.models.mistral5_nano.ordered_attention import _paired
from vllm_cdna2.models.mistral5_nano.ordered_device import OPTS
from vllm_cdna2.models.mistral5_nano.ordered_sigmoid import vector_softmax


@triton.jit
def _unpack(KV, Blocks, Offsets, Pad, Lut, Keys, Values, stride, N: tl.constexpr):
    # Read the four E4M3 groups and their exact stored FP32 scales. Lay
    # out both right operands with consecutive output columns per wave.
    i = tl.program_id(0)
    p = tl.program_id(1) * 16 + tl.arange(0, 16)
    d = tl.program_id(2) * 16 + tl.arange(0, 16)
    index = i * N + p
    base = KV + tl.load(Blocks + index) * stride + tl.load(Offsets + index) * 528
    pad = tl.load(Pad + i)
    for side in tl.static_range(2):
        col = side * 256 + d
        codes = tl.load(base[:, None] + col[None, :], ~pad, other=0)
        scales = (base + 512).to(tl.pointer_type(tl.float32))
        scale = tl.load(scales + side * 2 + tl.program_id(2) // 8, ~pad, other=0.0)
        x = tl.load(Lut + codes.to(tl.int32)) * scale[:, None]
        if side == 0:
            tl.store(Keys + (i * 256 + d[None, :]) * N + p[:, None], x)
        else:
            tl.store(Values + index[:, None] * 256 + d[None, :], x)


@triton.jit
def _product(A, B, Out, Lengths, N: tl.constexpr, SCORE: tl.constexpr):
    i = tl.program_id(0)
    h = tl.program_id(1)
    col = tl.program_id(2) * 64 + tl.arange(0, 64)
    length = tl.load(Lengths + i)
    if SCORE:
        paired = _paired(h, col, length)
        inner = 256
        width = N
        limit = 256
    else:
        paired = _paired(h, col, 256) & (length <= 256)
        inner = N
        width = 256
        limit = length // 8 * 8
    acc = tl.full((64,), 0.0, tl.float32)
    other = tl.full((64,), 0.0, tl.float32)
    row = i * 16 + h
    # Unroll independent loads, keeping each column's FMA chain intact.
    for j in tl.range(inner, loop_unroll_factor=8):
        a = tl.load(A + row * inner + j).to(tl.float32)
        b = tl.load(B + (i * inner + j) * width + col)
        separate = paired & (j < limit) & (j % 2 == 1)
        updated = tl.fma(b, a, tl.where(separate, other, acc))
        acc = tl.where(separate, acc, updated)
        other = tl.where(separate, updated, other)
    if SCORE:
        tl.store(Out + row * width + col, (acc + other) * 0.0625)
    else:
        tl.store(Out + row * width + col, (acc + other).to(tl.bfloat16))


def attention_chunk(pages, batch, q, ids, count, lut):
    # At most 256 MiB of unpacked KV. Reuse buffers for each slice.
    size = min(64, len(q))
    keys = lut.new_empty((size, 256, count))
    values = lut.new_empty((size, count, 256))
    scores = lut.new_empty((size, 16, count))
    result = torch.empty_like(q, memory_format=torch.contiguous_format)
    for start in range(0, len(q), size):
        sl = slice(start, start + size)
        blocks, offsets, pad, live = locations(pages, batch, ids[sl], start, count)
        n = len(blocks)
        _unpack[(n, count // 16, 16)](
            pages.kv, blocks, offsets, pad, lut, keys, values, pages.kv.stride(0), count, **OPTS
        )
        live[:, 0] |= pad
        lengths = live.sum(1, dtype=torch.int32)
        _product[(n, 16, count // 64)](q[sl].contiguous(), keys, scores, lengths, count, True, **OPTS)
        prob = vector_softmax(scores[:n], live)
        _product[(n, 16, 4)](prob, values, result[sl], lengths, count, False, **OPTS)
    return result
