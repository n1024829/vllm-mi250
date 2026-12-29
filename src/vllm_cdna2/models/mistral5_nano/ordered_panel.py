"""Opt-in TP1 emulation of the measured OpenBLAS Zen linear reduction.

Only exact BF16 or MX input products are used. The accumulation order differs
from the eight-way reduction used by the reference matrix-vector operation.
"""

import torch
import triton
import triton.language as tl

from vllm_cdna2.models.mistral5.mistral5_ops import _weights


def panel_sizes(k):
    if k <= 0 or k % 32:
        raise ValueError("Incomplete MX group")
    prefix = max(0, k // 320 - 1)
    tail = k - 320 * prefix
    parts = (tail // 2, tail // 2) if tail > 320 else (tail,)
    if any(i % 32 for i in parts):
        raise ValueError("Unverified panel boundary")
    return (320,) * prefix + parts


@triton.jit
def _add4(acc, vals, B: tl.constexpr):
    lo, hi = tl.split(tl.permute(tl.reshape(vals, (B, 2, 2)), (0, 2, 1)))
    a, b = tl.split(lo)
    c, d = tl.split(hi)
    return acc + a + b + c + d


@triton.jit
def _add16(acc, vals, B: tl.constexpr):
    lo, hi = tl.split(tl.permute(tl.reshape(vals, (B, 2, 8)), (0, 2, 1)))
    a, b = tl.split(tl.permute(tl.reshape(lo, (B, 2, 4)), (0, 2, 1)))
    c, d = tl.split(tl.permute(tl.reshape(hi, (B, 2, 4)), (0, 2, 1)))
    acc = _add4(acc, a, B)
    acc = _add4(acc, b, B)
    acc = _add4(acc, c, B)
    return _add4(acc, d, B)


@triton.jit
def _panels(
    X,
    W,
    S,
    Ids,
    Y,
    K: tl.constexpr,
    N: tl.constexpr,
    MODE: tl.constexpr,
    REPEAT: tl.constexpr,
    B: tl.constexpr,
    PREFIX: tl.constexpr,
    TAIL: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    rows = tl.program_id(1) * B + tl.arange(0, B)
    if MODE == "packed":
        expert = tl.load(Ids + token).to(tl.int64)
        names = expert * N + rows[:, None]
    else:
        names = rows[:, None].to(tl.int64)
    total = tl.full((B,), 0.0, tl.float32)
    part = tl.full((B,), 0.0, tl.float32)
    for start in range(0, K, 32):
        a = tl.load(X + token // REPEAT * K + start + tl.arange(0, 32))
        w = _weights(W, S, names, start, K, B, 32, MODE)
        products = w.to(tl.float32) * a[None, :].to(tl.float32)
        lo, hi = tl.split(tl.permute(tl.reshape(products, (B, 2, 16)), (0, 2, 1)))
        part = _add16(part, lo, B)
        part = _add16(part, hi, B)
        pos = start + 32
        flush = tl.where(pos <= PREFIX, pos % 320 == 0, (pos - PREFIX) % TAIL == 0)
        total = tl.where(flush, total + part, total)
        part = tl.where(flush, 0.0, part)
    tl.store(Y + token * N + rows, total)


@triton.jit
def _panels_tiled(
    X,
    W,
    S,
    Y,
    TOKENS,
    K: tl.constexpr,
    N: tl.constexpr,
    MODE: tl.constexpr,
    B: tl.constexpr,
    PREFIX: tl.constexpr,
    TAIL: tl.constexpr,
):
    # Reuse one decoded weight tile for two tokens. Flatten only the
    # independent token/output axes so each row retains its own panel sum.
    tokens = tl.program_id(0) * 2 + tl.arange(0, 2)
    rows = tl.program_id(1) * B + tl.arange(0, B)
    names = rows[:, None].to(tl.int64)
    total = tl.full((2 * B,), 0.0, tl.float32)
    part = tl.full((2 * B,), 0.0, tl.float32)
    for start in range(0, K, 32):
        a = tl.load(
            X + tokens[:, None] * K + start + tl.arange(0, 32)[None, :],
            mask=tokens[:, None] < TOKENS,
            other=0.0,
        )
        w = _weights(W, S, names, start, K, B, 32, MODE)
        products = w[None, :, :].to(tl.float32) * a[:, None, :].to(tl.float32)
        lo, hi = tl.split(tl.permute(tl.reshape(products, (2 * B, 2, 16)), (0, 2, 1)))
        part = _add16(part, lo, 2 * B)
        part = _add16(part, hi, 2 * B)
        pos = start + 32
        flush = tl.where(pos <= PREFIX, pos % 320 == 0, (pos - PREFIX) % TAIL == 0)
        total = tl.where(flush, total + part, total)
        part = tl.where(flush, 0.0, part)
    tl.store(
        Y + tokens[:, None] * N + rows[None, :], tl.reshape(total, (2, B)), mask=tokens[:, None] < TOKENS
    )


def project(x, w, s, ids, out, mode, repeat=1, *, prefill_tile=False):
    k, n = x.shape[-1], out.shape[-1]
    pieces = panel_sizes(k)
    tail = pieces[-1]
    prefix = k - tail * (2 if len(pieces) > 1 and pieces[-2] == tail else 1)
    if n % 16:
        raise ValueError("Incomplete projection tile")
    if prefill_tile and repeat == 1 and 16 < len(out) <= 512 and mode in ("bf16", "trunc_signed", "lookup"):
        _panels_tiled[(triton.cdiv(len(out), 2), n // 16)](
            x,
            w,
            s,
            out,
            len(out),
            k,
            n,
            mode,
            16,
            prefix,
            tail,
            num_warps=1,
            num_stages=1,
            enable_fp_fusion=False,
        )
        return
    _panels[(len(out), n // 16)](
        x,
        w,
        s,
        ids,
        out,
        k,
        n,
        mode,
        repeat,
        16,
        prefix,
        tail,
        num_warps=1,
        num_stages=1,
        enable_fp_fusion=False,
    )


def router_logits(x, weight):
    if (
        x.ndim != 2
        or not 1 <= len(x) <= 512
        or x.shape[1] != 3072
        or weight.shape != (512, 3072)
        or weight.device != x.device
        or not x.is_cuda
        or not weight.is_contiguous()
        or x.dtype != weight.dtype
        or x.dtype != torch.bfloat16
    ):
        raise ValueError("Unexpected router input")
    out = torch.empty((len(x), 512), device=x.device, dtype=torch.float32)
    project(x.contiguous(), weight, weight, weight, out, "bf16")
    return out
