"""Experimental serial TP1 MX projections for the Nano numerical study."""

from contextlib import contextmanager
from unittest.mock import patch

import triton
import triton.language as tl

from vllm_cdna2.models.mistral5 import mistral5_launch as launch
from vllm_cdna2.models.mistral5.mistral5_ops import _weights


@triton.jit
def _projection(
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
):
    token = tl.program_id(0).to(tl.int64)
    rows = tl.program_id(1) * B + tl.arange(0, B)
    if MODE == "packed":
        expert = tl.load(Ids + token).to(tl.int64)
        names = expert * N + rows[:, None]
    else:
        names = rows[:, None].to(tl.int64)
    sums = tl.full((B, 8), 0.0, tl.float32)
    for start in range(0, K, 32):
        a = tl.load(X + token // REPEAT * K + start + tl.arange(0, 32))
        w = _weights(W, S, names, start, K, B, 32, MODE)
        vals = w.to(tl.float32) * a[None, :].to(tl.float32)
        lo, hi = tl.split(tl.permute(tl.reshape(vals, (B, 2, 16)), (0, 2, 1)))
        v1, v2 = tl.split(tl.permute(tl.reshape(lo, (B, 2, 8)), (0, 2, 1)))
        v3, v4 = tl.split(tl.permute(tl.reshape(hi, (B, 2, 8)), (0, 2, 1)))
        sums = sums + v1 + v2 + v3 + v4
    left, right = tl.split(tl.permute(tl.reshape(sums, (B, 2, 4)), (0, 2, 1)))
    a0, a1 = tl.split(tl.reshape(left + right, (B, 2, 2)))
    left, r = tl.split(a0 + a1)
    tl.store(Y + token * N + rows, (left + r).to(tl.bfloat16))


@triton.jit
def _expert_four(X, W, S, Ids, Y, K: tl.constexpr, N: tl.constexpr, REPEAT: tl.constexpr, B: tl.constexpr):
    """BF16 bmm in the pinned CPU build uses four ordered partial sums."""
    token = tl.program_id(0).to(tl.int64)
    rows = tl.program_id(1) * B + tl.arange(0, B)
    expert = tl.load(Ids + token).to(tl.int64)
    names = expert * N + rows[:, None]
    sums = tl.full((B, 4), 0.0, tl.float32)
    for start in range(0, K, 32):
        a = tl.load(X + token // REPEAT * K + start + tl.arange(0, 32))
        w = _weights(W, S, names, start, K, B, 32, "packed")
        vals = w.to(tl.float32) * a[None, :].to(tl.float32)
        lo, hi = tl.split(tl.permute(tl.reshape(vals, (B, 2, 16)), (0, 2, 1)))
        v1, v2 = tl.split(tl.permute(tl.reshape(lo, (B, 2, 8)), (0, 2, 1)))
        v3, v4 = tl.split(tl.permute(tl.reshape(hi, (B, 2, 8)), (0, 2, 1)))
        x1, x2 = tl.split(tl.permute(tl.reshape(v1, (B, 2, 4)), (0, 2, 1)))
        x3, x4 = tl.split(tl.permute(tl.reshape(v2, (B, 2, 4)), (0, 2, 1)))
        x5, x6 = tl.split(tl.permute(tl.reshape(v3, (B, 2, 4)), (0, 2, 1)))
        x7, x8 = tl.split(tl.permute(tl.reshape(v4, (B, 2, 4)), (0, 2, 1)))
        sums = sums + x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8
    left, right = tl.split(tl.permute(tl.reshape(sums, (B, 2, 2)), (0, 2, 1)))
    a0, a1 = tl.split(left)
    a2, a3 = tl.split(right)
    tl.store(Y + token * N + rows, (a0 + a1 + a2 + a3).to(tl.bfloat16))


def projector(*, experts=False, panels=False, four=False, max_rows=1):
    if four and not experts:
        raise ValueError("Four-lane accumulation is specific to the expert bmm")
    base = launch.project

    def project(x, w, s, ids, out, mode, *, repeat=1, routing=None):
        if mode == "bf16" or (mode == "packed" and not experts):
            return base(x, w, s, ids, out, mode, repeat=repeat, routing=routing)
        n, k = out.shape[1], x.shape[1]
        packed = mode == "packed"
        if (
            routing is not None
            or not 1 <= len(out) <= max_rows * (10 if packed else 1)
            or k % 32
            or n % 8
            or len(x) * repeat != len(out)
            or mode not in ("trunc_signed", "lookup", "packed")
            or w.shape[-2:] != (n, k // 2 if packed else k)
            or s.shape[-2:] != (n, k // 32)
            or (
                packed and (w.shape[0] != 512 or ids.shape != (len(out) // 10, 10) or ids.numel() != len(out))
            )
            or not all(v.is_contiguous() and v.is_cuda for v in (x, w, s, ids, out))
        ):
            raise ValueError("Invalid ordered TP1 projection")
        if packed and four:
            if n % 16:
                raise ValueError("Expected complete expert tiles")
            _expert_four[(len(out), n // 16)](
                x, w, s, ids, out, k, n, repeat, 16, num_warps=1, num_stages=1, enable_fp_fusion=False
            )
            return
        if panels:
            from vllm_cdna2.models.mistral5_nano.ordered_panel import project as run

            return run(x, w, s, ids, out, mode, repeat)
        _projection[(len(out), n // 8)](
            x, w, s, ids, out, k, n, mode, repeat, 8, num_warps=1, num_stages=1, enable_fp_fusion=False
        )

    return project


@contextmanager
def ordered_mx(*, experts=False, panels=False, four=False):
    with patch.object(launch, "project", projector(experts=experts, panels=panels, four=four)):
        yield
