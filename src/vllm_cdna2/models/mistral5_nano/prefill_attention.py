"""Bounded FP32 scratch for multi-query ordered Nano attention."""

import torch
import triton
import triton.language as tl

from vllm_cdna2.models.mistral5_nano.candidate import locations
from vllm_cdna2.models.mistral5_nano.ordered_attention import _paired
from vllm_cdna2.models.mistral5_nano.ordered_device import OPTS
from vllm_cdna2.models.mistral5_nano.ordered_sigmoid import vector_softmax
from vllm_cdna2.models.mistral5_nano.sparse import TOP


@triton.jit
def _unpack(KV, Blocks, Offsets, Lengths, Lut, Scratch, stride, N: tl.constexpr, KEY: tl.constexpr):
    # Read the four E4M3 groups and their exact stored FP32 scales. Lay
    # out both right operands with consecutive output columns per wave.
    i = tl.program_id(0)
    length = tl.load(Lengths + i)
    # Match the 64-column score tile. Initialize its partial tail to zero
    # and leave later tiles untouched, including when reusing scratch.
    if tl.program_id(1) // 4 * 64 >= length:
        return
    p = tl.program_id(1) * 16 + tl.arange(0, 16)
    d = tl.program_id(2) * 16 + tl.arange(0, 16)
    index = i * N + p
    base = KV + tl.load(Blocks + index) * stride + tl.load(Offsets + index) * 528
    col = d if KEY else 256 + d
    codes = tl.load(base[:, None] + col[None, :], p[:, None] < length, other=0)
    scales = (base + 512).to(tl.pointer_type(tl.float32))
    group = tl.program_id(2) // 8
    scale = tl.load(scales + (group if KEY else 2 + group), p < length, other=0.0)
    x = tl.load(Lut + codes.to(tl.int32)) * scale[:, None]
    if KEY:
        tl.store(Scratch + (i * 256 + d[None, :]) * N + p[:, None], x)
    else:
        tl.store(Scratch + index[:, None] * 256 + d[None, :], x)


@triton.jit
def _product(A, B, Out, Lengths, N: tl.constexpr, SCORE: tl.constexpr):
    i = tl.program_id(0)
    h = tl.program_id(1)
    col = tl.program_id(2) * 64 + tl.arange(0, 64)
    length = tl.load(Lengths + i)
    row = i * 16 + h
    if SCORE:
        if tl.program_id(2) * 64 >= length:
            tl.store(Out + row * N + col, 0.0)
            return
        paired = _paired(h, col, length)
        inner = 256
        steps = 256
        width = N
        limit = 256
    else:
        paired = _paired(h, col, 256) & (length <= 256)
        inner = N
        steps = length
        width = 256
        limit = length // 8 * 8
    acc = tl.full((64,), 0.0, tl.float32)
    other = tl.full((64,), 0.0, tl.float32)
    # Unroll independent loads, keeping each column's FMA chain intact.
    for j in tl.range(steps, loop_unroll_factor=8):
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


def attention_chunk(pages, batch, q, ids, count, lut, *, fused_softmax=False):
    if (
        count not in (64, 128, 256, 512, 1024, TOP)
        or q.shape != (len(batch.slots), 16, 256)
        or not 1 <= len(q) <= 512
        or ids.shape != (len(q), TOP)
        or pages.draft
    ):
        raise ValueError("Expected packed target attention rows")
    softmax = vector_softmax
    if fused_softmax:
        if count != TOP or len(q) <= 16 or torch.cuda.is_current_stream_capturing():
            raise ValueError("Expected uncaptured Nano prefill at 2048 keys")
        from vllm_cdna2.models.mistral5_nano.short_softmax import prefill_probabilities

        softmax = prefill_probabilities
    # Score consumes K before mix needs V. Reuse one allocation on the
    # current stream for [query, dim, key] then [query, key, dim].
    size = min(64, len(q))
    scratch = lut.new_empty((size, count, 256))
    scores = lut.new_empty((size, 16, count))
    result = torch.empty_like(q, memory_format=torch.contiguous_format)
    for start in range(0, len(q), size):
        sl = slice(start, start + size)
        blocks, offsets, pad, live = locations(pages, batch, ids[sl], start, count, packed=True)
        n = len(blocks)
        # Keep raw pointer walks inside the allocated width even while
        # the asynchronous causal check is pending.
        lengths = batch.ends[sl].clamp(0, count)
        unpack = _unpack[(n, count // 16, 16)]
        args = pages.kv, blocks, offsets, lengths, lut, scratch, pages.kv.stride(0), count
        unpack(*args, True, **OPTS)
        # Give softmax one finite score for padding. Both products use
        # the real zero length and must never read its stale KV scratch.
        live[:, 0] |= pad
        _product[(n, 16, count // 64)](q[sl].contiguous(), scratch, scores, lengths, count, True, **OPTS)
        prob = softmax(scores[:n], live)
        unpack(*args, False, **OPTS)
        _product[(n, 16, 4)](prob, scratch, result[sl], lengths, count, False, **OPTS)
        del prob
    return result
