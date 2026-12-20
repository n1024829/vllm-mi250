# SPDX-License-Identifier: Apache-2.0
"""NV quantisation run-to-run determinism on a real gfx90a device.

Promoted from the `nv_tie_dump.py` diagnostic written to attribute the two
2026-11-30 `inkling.8` projection failures. The diagnostic's other arms are
already permanent gates in the shipped suite
(`tests/models/inkling2/test_cdna2.py`, series `0006`): the two-chain
envelope, the RowMax bit-compare, and the projection reference built from
the kernel's own quantised activations. What no shipped test asserted is
that `_quantize_rows` is bit-deterministic across invocations — the property
the whole envelope argument rests on: the same input must always produce
the same stored codes, so a boundary flip is a property of the input and
the hardware's software fp32 division, never of the run.
"""

from __future__ import annotations

import pytest
import torch
from vllm.platforms import current_platform
from vllm.triton_utils import triton

from vllm_cdna2.models.inkling2.backend.ops.cdna2 import _quantize_rows

pytestmark = [
    pytest.mark.accuracy,
    pytest.mark.skipif(
        not (
            current_platform.is_rocm()
            and current_platform.is_device_capability(90)
        ),
        reason="NV quantisation determinism requires gfx90a",
    ),
]


@pytest.mark.parametrize("k", [128, 2304])
@pytest.mark.parametrize("repeat", [1, 2])
def test_quantize_rows_is_run_to_run_deterministic(repeat, k):
    # Same construction as the packed-projection tests: seed 32, one zeroed
    # row, both widths. Determinism must hold at the 2304-wide shapes whose
    # e2m1-boundary elements are exactly where the software division bites.
    gen = torch.Generator().manual_seed(32)
    x = torch.randn(24 // repeat, k, generator=gen).bfloat16().to("cuda")
    x[1].zero_()
    block = triton.next_power_of_2(k)

    def run():
        act = torch.empty_like(x, dtype=torch.float16)
        row_max = x.new_empty(x.shape[0], dtype=torch.float32)
        _quantize_rows[(x.shape[0],)](
            x, act, row_max, k, block, True, enable_fp_fusion=False
        )
        return act, row_max

    act1, max1 = run()
    act2, max2 = run()

    # Bit comparison, not tolerance: a single differing stored code anywhere
    # (or one differing RowMax) makes the run non-reproducible, which would
    # invalidate the envelope's premise and every exact-chain claim.
    assert torch.equal(act1.view(torch.int16), act2.view(torch.int16))
    assert torch.equal(max1, max2)
