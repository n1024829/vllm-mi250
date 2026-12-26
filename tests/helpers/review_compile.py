# SPDX-License-Identifier: Apache-2.0
"""Offline gfx90a compilation checks for review-mandated index width."""

from __future__ import annotations

import ctypes
import importlib
import re

import pytest
import torch  # noqa: F401  # This fresh compiler process must initialise ROCm before vLLM.
import vllm.triton_utils as triton_utils
import vllm.triton_utils.importing as triton_importing

# No GPU driver is present on the build host, but the ROCm compiler can still
# emit gfx90a TTIR. Force the real Triton module instead of vLLM's placeholder.
triton_importing.HAS_TRITON = True
importlib.reload(triton_utils)

from triton.backends.compiler import GPUTarget  # noqa: E402
from triton.compiler import ASTSource  # noqa: E402

from vllm_cdna2.models.inkling2.backend.ops.cdna2 import _quantize_rows  # noqa: E402

pytestmark = pytest.mark.cpu


def test_mini_activation_offset_boundary_requires_64_bit():
    # First zero-based program ID whose Mini K=2304 offset exceeds i32.
    row = 932_068
    k = 2304
    offset = row * k
    assert offset > (1 << 31) - 1
    assert ctypes.c_int32(offset).value != offset
    assert ctypes.c_int64(offset).value == offset


def test_quantize_rows_gfx90a_ttir_uses_i64_multiplication():
    source = ASTSource(
        fn=_quantize_rows,
        signature={"X": "*bf16", "Out": "*fp16", "RowMax": "*fp32"},
        constexprs={"K": 2304, "B": 4096, "NV": True},
    )
    compiled = triton_utils.triton.compile(
        source,
        target=GPUTarget("hip", "gfx90a", 64),
        options={"num_warps": 4, "num_stages": 1, "enable_fp_fusion": False},
    )
    ttir = compiled.asm["ttir"]
    assert re.search(r"arith\.muli[^\n]*:\s*i64", ttir), ttir
