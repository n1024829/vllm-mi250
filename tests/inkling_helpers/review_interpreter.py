# SPDX-License-Identifier: Apache-2.0
"""Triton-interpreter CPU regressions for non-finite quantization handling."""

from __future__ import annotations

import importlib
import inspect
import os

os.environ["TRITON_INTERPRET"] = "1"

import pytest
import torch

# vLLM normally replaces Triton with a placeholder when no GPU driver is
# active. The interpreter needs the real JIT implementation even on CPU.
import vllm.triton_utils as triton_utils
import vllm.triton_utils.importing as triton_importing

triton_importing.HAS_TRITON = True
importlib.reload(triton_utils)

from cdna2_inkling.ops.cdna2 import (  # noqa: E402
    _quantize_rows,
    _round_e2m1,
    _round_e4m3,
)
from vllm.triton_utils import tl, triton  # noqa: E402

pytestmark = pytest.mark.cpu


@triton.jit
def _rounding_kernel(X, E2, E4, N: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    mask = offsets < N
    x = tl.load(X + offsets, mask, other=0)
    tl.store(E2 + offsets, _round_e2m1(x), mask)
    tl.store(E4 + offsets, _round_e4m3(x), mask)


def test_rounding_propagates_nonfinite_and_preserves_signed_zero():
    values = torch.tensor(
        [float("nan"), float("inf"), -float("inf"), 0.0, -0.0, 1.0]
    )
    e2 = torch.empty_like(values)
    e4 = torch.empty_like(values)
    _rounding_kernel[(1,)](
        values, e2, e4, N=values.numel(), BLOCK=8, enable_fp_fusion=False
    )
    assert torch.isnan(e2[:3]).all()
    assert torch.isnan(e4[:3]).all()
    assert torch.equal(torch.signbit(e2[3:5]), torch.signbit(values[3:5]))
    assert torch.equal(torch.signbit(e4[3:5]), torch.signbit(values[3:5]))
    assert e2[5] == 1 and e4[5] == 1


@pytest.mark.parametrize("nv", [True, False])
def test_quantize_rows_fails_closed_for_every_nonfinite_row(nv):
    row = torch.tensor(
        [
            [float("nan"), 1.0],
            [float("inf"), 1.0],
            [-float("inf"), 1.0],
            [float("nan"), float("nan")],
        ]
    ).repeat(1, 64)
    act = torch.empty_like(row, dtype=torch.float16 if nv else torch.bfloat16)
    row_max = torch.empty(4, dtype=torch.float32)
    _quantize_rows[(4,)](
        row, act, row_max, 128, 128, nv, enable_fp_fusion=False
    )
    assert torch.isnan(act.float()).all()
    assert torch.isnan(row_max).all()


def test_quantize_rows_uses_64_bit_row_offsets_for_load_and_store():
    source = inspect.getsource(getattr(_quantize_rows, "fn", _quantize_rows))
    assert "row = tl.program_id(0).to(tl.int64)" in source
    assert source.count("row * K") == 3
