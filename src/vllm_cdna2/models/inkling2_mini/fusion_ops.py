# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device helpers for opt-in Mini TP1 fusion variants."""

import torch
from vllm.triton_utils import tl, triton

from vllm_cdna2.kernels.common.inkling import (
    _gated_activation,
    _quantize_finite,
)
from vllm_cdna2.kernels.common.inkling import (
    activation_table as activation_table,
)


@triton.jit
def _mini_activate(Pairs, Gamma, Table, Out, K: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, B)
    x = _gated_activation(Pairs, Gamma, Table, row, K, B)
    tl.store(Out + row * K + col, x, col < K)


@triton.jit
def _mini_sum8(Down, Out, H: tl.constexpr, BLOCK: tl.constexpr):
    token = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    # Historical ReduceOp<..., float, 4, 8> on the non-contiguous axis.
    # Preserve its four accumulators, including the initial positive zero.
    acc = tl.full((BLOCK,), 0.0, tl.float32)
    for i in tl.static_range(4):
        base = (token * 8 + i) * H + col
        first = tl.load(Down + base).to(tl.float32)
        second = tl.load(Down + base + 4 * H).to(tl.float32)
        acc += (0.0 + first) + second
    tl.store(Out + token * H + col, acc.to(tl.bfloat16))


def supports(x, gate, exp, pairs, gamma):
    """Shape/metadata only. No synchronization, host reads or workspaces."""
    t = x.shape[0]
    if not (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.shape == (t, 2304)
        and t > 0
        and gate.topk == 8
        and gate.weight.shape == (128, 2304)
        and exp.ep_size == 1
        and exp.ep_rank == 0
        and exp.num_experts == 128
        and exp.intermediate_size == 1152
        and exp.gate_cap == 4
        and exp.up_cap == 25
        and pairs.shape == (8 * t, 2304)
        and pairs.dtype == torch.bfloat16
        and gamma.shape == (t, 8)
        and gamma.dtype == torch.float32
        and all(a.device == x.device and a.is_contiguous() for a in (pairs, gamma))
    ):
        return False
    nv = getattr(exp, "w2_weight_amax", None) is not None
    for name, k in (("w13", 2304), ("w2", 1152)):
        weight = getattr(exp, name + "_weight")
        scale = getattr(exp, name + "_weight_scale")
        maximum = getattr(exp, name + "_weight_amax", None)
        den = getattr(exp, name + "_weight_outer_scale_denominator", None)
        if (
            weight.shape != (128, 2304, k // (2 if nv else 1))
            or scale.shape != (128, 2304, k // (16 if nv else 32))
            or weight.dtype != (torch.uint8 if nv else torch.float8_e4m3fn)
            or scale.dtype != (torch.float8_e4m3fn if nv else torch.uint8)
            or not all(a.is_contiguous() and a.device == x.device for a in (weight, scale))
        ):
            return False
        if nv:
            if any(
                a is None
                or a.dtype != torch.float32
                or a.shape != (n,)
                or a.device != x.device
                or not a.is_contiguous()
                for a, n in ((maximum, 128), (den, 1))
            ):
                return False
        elif maximum is not None or den is not None:
            return False
    return True


def activate(pairs, gamma, table):
    out = pairs.new_empty((pairs.shape[0], 1152))
    _mini_activate[(pairs.shape[0],)](
        pairs.view(torch.int32),
        gamma,
        table,
        out,
        1152,
        2048,
        num_warps=4,
        num_stages=1,
        enable_fp_fusion=False,
    )
    return out


def combine(down, x):
    out = torch.empty_like(x)
    _mini_sum8[(x.shape[0], 9)](down, out, 2304, 256, num_warps=1, num_stages=1, enable_fp_fusion=False)
    return out


@triton.jit
def _mini_prepare(Pairs, Gamma, Table, Out, RowMax, K: tl.constexpr, B: tl.constexpr, NV: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, B)
    x = _gated_activation(Pairs, Gamma, Table, row, K, B).to(tl.float32)
    nonfinite = (x != x) | (tl.abs(x) == float("inf"))
    if tl.sum(nonfinite.to(tl.int32), 0) != 0:
        nan = tl.full((B,), float("nan"), tl.float32)
        tl.store(Out + row * K + cols, nan, cols < K)
        tl.store(RowMax + row, float("nan"))
        return
    result = _quantize_finite(x, RowMax, row, B, NV)
    tl.store(Out + row * K + cols, tl.reshape(result, (B,)), cols < K)


def prepare(pairs, gamma, table, nv):
    m = pairs.shape[0]
    act = pairs.new_empty((m, 1152), dtype=torch.float16 if nv else torch.bfloat16)
    maxima = pairs.new_empty(m, dtype=torch.float32)
    _mini_prepare[(m,)](
        pairs.view(torch.int32),
        gamma,
        table,
        act,
        maxima,
        1152,
        2048,
        nv,
        num_warps=4,
        num_stages=1,
        enable_fp_fusion=False,
    )
    return act, maxima


class MiniFusion:
    """Per-model opt-in operations. Return None to use the shared unfused path."""

    supports = staticmethod(supports)

    def __init__(self, variant, table):
        self.variant = variant
        self.table = table

    def activation(self, pairs, gamma, nv):
        table = self.table
        if (
            table is None
            or table.device != pairs.device
            or table.dtype != torch.float32
            or table.shape != (2, 65536)
            or not table.is_contiguous()
        ):
            return None
        if self.variant == "activation":
            return activate(pairs, gamma, table), None
        if self.variant == "A":
            return prepare(pairs, gamma, table, nv)
        return None

    def reduce(self, down, x):
        if (
            self.variant == "B"
            and down.is_contiguous()
            and down.dtype == torch.bfloat16
            and down.shape == (8 * x.shape[0], 2304)
            and down.device == x.device
        ):
            return combine(down, x)
        return None
