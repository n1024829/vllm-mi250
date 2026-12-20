# SPDX-License-Identifier: Apache-2.0
"""Compiled-kernel regressions that require a real gfx90a device."""

from __future__ import annotations

import re

import pytest
import torch
from vllm.platforms import current_platform

from vllm_cdna2.models.inkling2.backend.ops.cdna2 import _quantize_rows

pytestmark = [
    pytest.mark.accuracy,
    pytest.mark.skipif(
        not (
            current_platform.is_rocm()
            and current_platform.is_device_capability(90)
        ),
        reason="compiled CDNA2 TTIR inspection requires gfx90a",
    ),
]


def test_quantize_rows_compiles_i64_activation_offsets():
    x = torch.empty((1, 2304), device="cuda", dtype=torch.bfloat16)
    act = torch.empty_like(x, dtype=torch.float16)
    row_max = torch.empty(1, device="cuda", dtype=torch.float32)
    compiled = _quantize_rows.warmup(
        x,
        act,
        row_max,
        2304,
        4096,
        True,
        grid=(1,),
        enable_fp_fusion=False,
    )
    ttir = compiled.asm["ttir"]
    assert re.search(r"arith\.muli[^\n]*:\s*i64", ttir), ttir
