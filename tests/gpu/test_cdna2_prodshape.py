# SPDX-License-Identifier: Apache-2.0
"""Production-shape NV quantisation gates for `_quantize_rows` on gfx90a.

The in-tree CDNA2 tests gate the kernel at the oracle's own geometry and
the packed-projection shapes (64/2304 wide, 24-row routing). The live
path for this checkpoint is hidden 2304 with chunk widths to 512 tokens
and a second quantisation over (tokens*topk, 1152) activated rows -
the geometry where the 2026-12-09 hardware investigation caught the
stored fp16 activation leaving the in-tree two-chain envelope: 4 input
elements (tokens 7/33, the kernel's `tl.div_rn` reciprocal landing 1 ulp
off both exact chains at an e2m1 tie) and 5 downstream elements, the
flip cascading through sigmoid/softcap into the full-layer comparison.

Series `0016` replaces the kernel's four inexact `tl.div_rn` sites with
`_rn_div`, an f64-computed correctly-rounded fp32 division. The first
`inkling.16` run (2026-12-10) then caught the ORACLE carrying the same
defect class: torch's python-scalar/fp32-tensor division is 1 ulp off the
correctly-rounded quotient at 25/65 production rows, so the correctly
rounded kernel failed this very gate (202 stored elements at rows=65, 5
outside both chains, 64 downstream) - reproduced bit-exactly on the
GPU-less build host from these gates' own CPU-seeded inputs. Series `0017`
re-expresses the oracle's three division sites in the same `_rn_div` form,
so both sides of the comparison are correctly rounded by construction.
This module pins that contract at the production shapes:

1. bit-exact equality with the source chain - the `0016` contract.
   Any element outside the source chain is a regression (on the
   unpatched kernel this fails at the boundary elements; the
   discriminating hardware evidence is the 2026-12-09 record);
2. the two-chain envelope, the in-tree `0006` methodology, now at
   production geometry - belt and braces: with `0016` the ambiguity
   collapses to the source chain everywhere;
3. both gates on the downstream activated stage (tokens*topk, 1152).

The envelope helpers are imported from the in-tree oracle module -
never transcribed (the 2026-11-29 lesson: an oracle rebuilt to round
the same target differently flips rare blocks and lies).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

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
        reason="production-shape NV quantisation requires gfx90a",
    ),
]

HIDDEN = 2304
INTER = 1152
TOPK = 8
K_TOKENS = (65, 130, 260, 512)
_ORACLE_PATH = Path(__file__).with_name("test_cdna2.py")


def _oracle():
    if not _ORACLE_PATH.is_file():
        pytest.fail(f"in-tree oracle module missing: {_ORACLE_PATH}")
    spec = importlib.util.spec_from_file_location(
        "inkling2_cdna2_oracle", _ORACLE_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_kernel(x):
    k = x.shape[1]
    act = torch.empty_like(x, dtype=torch.float16)
    row_max = x.new_empty(x.shape[0], dtype=torch.float32)
    _quantize_rows[(x.shape[0],)](
        x, act, row_max, k, triton.next_power_of_2(k), True,
        enable_fp_fusion=False,
    )
    return act, row_max


def _mismatch_report(stored, source, label):
    bad = stored != source
    count = int(bad.sum())
    first = bad.nonzero()[:4].tolist()
    return f"{label}: {count} elements outside the source chain, first {first}"


@pytest.mark.parametrize("rows", K_TOKENS)
def test_input_quantization_matches_source_chain_bit_exact(rows):
    # The 0016 contract: _rn_div reproduces the CPU correctly-rounded
    # division, so the kernel's stored fp16 activation IS the source
    # chain at every production shape. The zeroed row exercises the
    # s6 == 0 -> 1/0 -> inf -> clamp path of the reciprocal.
    helpers = _oracle()
    gen = torch.Generator().manual_seed(1609)
    x = torch.randn(rows, HIDDEN, generator=gen).bfloat16().to("cuda")
    x[rows // 2].zero_()
    stored, row_max = _run_kernel(x)
    source, alt, ambiguous, ref_max = helpers.nv_quantization_envelope(
        x.float().cpu()
    )
    stored_cpu = stored.float().cpu()
    assert torch.equal(row_max.cpu(), ref_max), "RowMax left the exact maximum"
    assert torch.equal(stored_cpu, source), _mismatch_report(
        stored_cpu, source, f"rows={rows}"
    )


@pytest.mark.parametrize("rows", K_TOKENS)
def test_input_quantization_two_chain_envelope(rows):
    # The in-tree 0006 methodology at production geometry: the kernel
    # must match the source chain everywhere except at e2m1-boundary
    # elements, where either exact chain is accepted.
    helpers = _oracle()
    gen = torch.Generator().manual_seed(1609)
    x = torch.randn(rows, HIDDEN, generator=gen).bfloat16().to("cuda")
    x[rows // 2].zero_()
    stored, row_max = _run_kernel(x)
    source, alt, ambiguous, ref_max = helpers.nv_quantization_envelope(
        x.float().cpu()
    )
    stored_cpu = stored.float().cpu()
    outside = (stored_cpu != source) & ~ambiguous
    assert not outside.any(), (
        f"rows={rows}: kernel NV quantisation left the two-chain "
        f"envelope at {int(outside.sum())} elements"
    )
    assert ((stored_cpu == source) | (stored_cpu == alt)).all(), (
        f"rows={rows}: kernel value matches neither exact chain at a "
        f"boundary element"
    )


@pytest.mark.parametrize("tokens", K_TOKENS)
def test_downstream_activated_quantization_gates(tokens):
    # The second _quantize_rows invocation in Cdna2MoE.forward operates
    # on (tokens*topk, intermediate) activated rows. The 2026-12-09
    # investigation found 5 out-of-envelope elements at exactly this
    # stage; both gates apply at the same geometry.
    helpers = _oracle()
    rows = tokens * TOPK
    gen = torch.Generator().manual_seed(912)
    spread = torch.linspace(0.05, 40.0, rows).bfloat16().to("cuda")
    x = (torch.randn(rows, INTER, generator=gen).bfloat16().to("cuda").abs() * spread[:, None]).bfloat16()
    stored, row_max = _run_kernel(x)
    source, alt, ambiguous, ref_max = helpers.nv_quantization_envelope(
        x.float().cpu()
    )
    stored_cpu = stored.float().cpu()
    assert torch.equal(row_max.cpu(), ref_max), "RowMax left the exact maximum"
    outside = (stored_cpu != source) & ~ambiguous
    assert not outside.any(), (
        f"tokens={tokens}: downstream quantisation left the two-chain "
        f"envelope at {int(outside.sum())} elements"
    )
    assert torch.equal(stored_cpu, source), _mismatch_report(
        stored_cpu, source, f"tokens={tokens} downstream"
    )

pytestmark=pytest.mark.architecture
