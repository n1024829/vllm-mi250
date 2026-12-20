# SPDX-License-Identifier: Apache-2.0
"""M-independence gates for the inkling2 amd serving path (`0018` and `0019`).

The R10 batch-isolation poison was convicted 2026-12-11: the same
request's outputs depended on its batch neighbours because two compute
sites keyed their kernel arithmetic on the batched token count M -

- the attention projections were plain `nn.functional.linear`, so
  torch picked its GEMM tiling from M: the live ARM L run convicted
  `layers.0` (per-row probes pinned the q/k/v/wo_ud projections
  before the sconv; M=65 vs M=130 flipped 69 columns on identical
  rows at ~1 ulp bf16, and padding to a fixed M made them
  bit-identical);
- the attn_res dispatch switched kernels at
  `num_tokens * num_q <= 256`: a 65-token single (195) took the row
  kernel, a 130-token pair (390) the tiled kernel - and forcing the
  row kernel healed the pair.

`0018` routes the projections through `linear_k_groups` - fp32
accumulation in ordered 1024-wide K groups, per-row arithmetic
independent of M by construction, already the tree's reference
definition of a bf16 linear (the MoE router gate and the sconv
weight_proj route through it) - and pins attn_res to the row kernel
at every size.

This module pins the contract where it is cheapest to break:

1. `linear_k_groups` rows are bit-identical at any M: the convicted
   pair (65, 130) - which also crosses the kernel's own BM regime -
   a BM/BN cross (16, 200), and the split-K boundary (4095, 4096):
   partials summed by the ordered sum kernel vs the in-kernel
   ordered group loop must be the same fp32 adds in the same order.
2. `attn_res` rows are bit-identical at the convicted regime pair
   (65, 130 with num_q=3 - exactly the single/pair shapes that took
   different kernels before `0018`) and (130, 260).
3. Source tripwires on the applied tree: `_project` and the wo_ud
   return must call `linear_k_groups` and no `nn.functional.linear`;
   the attn_res dispatch must carry no `num_tokens * num_q`
   threshold. These catch a silent revert the bit tests cannot
   (`linear_k_groups` and the row kernel both exist before `0018`).
4. An f64 sanity chain for `linear_k_groups`: not the contract (the
   k-group order IS the tree's canonical linear), a gross-breakage
   guard.

The output-head test uses the stock Mini FP32 output with BF16 inputs
at the R26 geometries. Decode split-kv, fused routing and multi-chunk
prefill still require separate attribution.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from vllm.platforms import current_platform

from vllm_cdna2.models.inkling2.backend.ops.attn_res import attn_res
from vllm_cdna2.models.inkling2_mini.components import dynamic_tap_check


def _linear_k_groups():
    # Deferred: importing ops.linear eagerly initialises the ROCm platform
    # (vllm.platforms.rocm), which raises without a GPU; the module must
    # stay collectable - and skip cleanly - on GPU-less hosts.
    from vllm_cdna2.models.inkling2.backend.ops.linear import linear_k_groups

    return linear_k_groups

pytestmark = [
    pytest.mark.accuracy,
    pytest.mark.skipif(
        not (
            current_platform.is_rocm()
            and current_platform.is_device_capability(90)
        ),
        reason="M-independence gates require gfx90a",
    ),
]

K = 2048
N = 512
D = 512
NUM_Q = 3


def _bits(y: torch.Tensor) -> torch.Tensor:
    return y.view(torch.int16) if y.dtype == torch.bfloat16 else y


def _seeded(rows: int, cols: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(rows, cols, generator=gen).bfloat16().to("cuda")


def _weight(seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(N, K, generator=gen).bfloat16().to("cuda")


@pytest.mark.parametrize(
    "rows_a,rows_b,seed",
    [
        (65, 130, 20261211),  # the convicted pair; crosses BM 16->64
        (16, 200, 20261212),  # crosses BM and BN regimes
        (4095, 4096, 20261213),  # the split-K boundary: split -> in-kernel
    ],
)
def test_linear_k_groups_rows_m_independent(rows_a, rows_b, seed):
    """Identical content rows must read back bit-identically at any M."""
    linear_k_groups = _linear_k_groups()
    w = _weight(seed)
    x_a = _seeded(rows_a, K, seed)
    y_a = linear_k_groups(x_a, w, torch.bfloat16)
    x_b = torch.cat([x_a, _seeded(rows_b - rows_a, K, seed + 1)])
    y_b = linear_k_groups(x_b, w, torch.bfloat16)
    assert torch.equal(_bits(y_b[:rows_a]), _bits(y_a)), (
        f"rows 0..{rows_a - 1} differ between M={rows_a} and M={rows_b}: "
        "linear_k_groups per-row arithmetic is M-dependent (the R10 class)"
    )


def test_linear_k_groups_matches_f64_chain():
    """Gross-breakage sanity, not the contract: the ordered k-group fp32
    accumulation of exact bf16 products must sit within fp32 summation
    error of the f64 chain."""
    linear_k_groups = _linear_k_groups()
    w = _weight(3112)
    x = _seeded(130, K, 4113)
    y = linear_k_groups(x, w, torch.float32).cpu()
    ref = (x.cpu().double() @ w.cpu().double().T).float()
    torch.testing.assert_close(y, ref, rtol=1e-3, atol=1e-2)


def _attn_res_inputs(tokens: int, seed: int):
    gen = torch.Generator().manual_seed(seed)
    last = torch.randn(tokens, D, generator=gen).bfloat16().to("cuda")
    stack = (
        torch.randn(5, tokens, D, generator=gen).bfloat16().to("cuda")
    )
    addend = torch.randn_like(last)
    queries = torch.randn(NUM_Q, D, generator=gen).to("cuda")
    norm_w = torch.randn(NUM_Q, D, generator=gen).to("cuda")
    return stack, last, addend, queries, norm_w


@pytest.mark.parametrize(
    "tok_a,tok_b,with_addend",
    [
        (65, 130, True),  # 195 vs 390: the pre-0018 kernel switch
        (130, 260, False),  # both post-threshold, still one path
    ],
)
def test_attn_res_rows_m_independent(tok_a, tok_b, with_addend):
    """The mix rows must be bit-identical at any num_tokens: before `0018`
    the (65, 130) pair took different kernels (195 <= 256 < 390)."""
    stack, last, addend, queries, norm_w = _attn_res_inputs(tok_a, 5112)
    y_a = attn_res(
        stack,
        last,
        addend if with_addend else None,
        queries,
        norm_w,
        1e-6,
        True,
    )
    extra = torch.randn(
        5, tok_b - tok_a, D, generator=torch.Generator().manual_seed(5113)
    ).bfloat16().to("cuda")
    last_b = torch.cat(
        [last, torch.randn(tok_b - tok_a, D).bfloat16().to("cuda")]
    )
    stack_b = torch.cat([stack, extra], dim=1)
    addend_b = (
        torch.cat([addend, torch.randn(tok_b - tok_a, D).bfloat16().to("cuda")])
        if with_addend
        else None
    )
    y_b = attn_res(
        stack_b, last_b, addend_b, queries, norm_w, 1e-6, True
    )
    assert torch.equal(_bits(y_b[:, :tok_a]), _bits(y_a)), (
        f"attn_res rows 0..{tok_a - 1} differ between T={tok_a} and "
        f"T={tok_b}: the dispatch still switches kernels by batch size"
    )


def _applied_source(relative: str) -> str:
    """The source of a file in the APPLIED tree (never a repo copy):
    the tripwires must read what the image actually serves."""
    from vllm_cdna2.models.inkling2 import backend
    path = Path(backend.__file__).parent / relative
    if not path.is_file():
        pytest.fail(f"applied-tree file missing: {path}")
    return path.read_text()


def test_attention_projections_route_k_group():
    """Tripwire against a silent revert: `_project` and the wo_ud return
    must call linear_k_groups; torch's F.linear must be gone from the
    attention module (it is what keyed the tiling on M)."""
    src = _applied_source("attention.py")
    assert "nn.functional.linear" not in src, (
        "attention.py still routes a projection through torch's F.linear - "
        "its GEMM tiling is M-dependent (the R10 poison class)"
    )
    assert src.count("linear_k_groups(") >= 5, (
        "expected the merged qkvr, q-side, k, v and wo_ud projections "
        "to route through linear_k_groups"
    )


def test_attn_res_dispatch_has_no_size_switch():
    """Tripwire against a silent revert: the dispatch must not choose
    kernels from num_tokens*num_q."""
    src = _applied_source("ops/attn_res.py")
    assert "num_tokens * num_q <= 256" not in src, (
        "attn_res still switches kernels on batch composition"
    )
    assert "_attn_res_row_kernel[grid]" in src


@pytest.mark.parametrize("batch_rows,seed", [(512, 20261214), (130, 20261215)])
def test_dynamic_taps_rows_m_independent(batch_rows, seed):
    result = dynamic_tap_check(torch, batch_rows, seed)
    assert result["verdict"] == "pass", result


def test_dynamic_taps_routes_k_group():
    from vllm_cdna2.models.inkling2.backend.sconv import Inkling2ShortConv

    source = inspect.getsource(Inkling2ShortConv.dynamic_taps)
    assert "return linear_k_groups(x.contiguous(), self.weight_proj, x.dtype)" in source
    assert "nn.functional.linear" not in source and "self.weight_proj.shape" not in source


@pytest.mark.parametrize("rows", [130, 512])
def test_stock_mini_fp32_head_rows_m_independent(rows):
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod

    # Upstream's 8192-column stand-in for the vocabulary shard. Invoke the
    # installed head with the output dtype selected by the stock Inkling config.
    processor = LogitsProcessor.__new__(LogitsProcessor)
    processor.head_dtype = torch.float32
    head = SimpleNamespace(weight=_seeded(8192, 2304, 6121), quant_method=UnquantizedEmbeddingMethod())
    x = _seeded(rows, 2304, 6122)
    solo = processor._apply_head(head, x[:65], None)
    batch = processor._apply_head(head, x, None)
    assert solo.shape == (65, 8192) and batch.shape == (rows, 8192)
    assert solo.dtype == batch.dtype == torch.float32
    assert torch.isfinite(solo).all() and torch.isfinite(batch).all()
    mismatch = (solo.view(torch.int32) != batch[:65].view(torch.int32)).sum().item()
    assert mismatch == 0, f"M=65 vs {rows}: {mismatch} logits differ, max delta {(solo - batch[:65]).abs().max().item()}"


@pytest.mark.parametrize("nv", [True, False])
@pytest.mark.parametrize("ties", [True, False])
@pytest.mark.parametrize("sharded", [True, False])
@torch.inference_mode()
def test_live_cdna2_router(dist_init, monkeypatch, nv, ties, sharded):
    from test_cdna2 import make_cdna2_moe

    from vllm_cdna2.models.inkling2.backend import moe as backend

    model, cfg = make_cdna2_moe(nv)
    assert type(model).forward is backend.Cdna2MoE.forward
    if ties:
        model.gate.weight.zero_()
        model.gate.bias.zero_()
    if sharded:
        model.expert_map[1::2] = -1
    linear, align = backend.linear_k_groups, backend.moe_align_block_size
    observed = {}

    def capture(x, weight):
        value = linear(x, weight)
        observed["logits"] = value.clone()
        return value

    def routes(ids, tile, *args, **kwargs):
        assert tile == 16
        observed["ids"] = ids.long().clone()
        return align(ids, tile, *args, **kwargs)

    monkeypatch.setattr(backend, "linear_k_groups", capture)
    monkeypatch.setattr(backend, "moe_align_block_size", routes)
    target = torch.randn(cfg.hidden_size, device="cuda").bfloat16()
    baseline = None
    for count in (1, 15, 16, 17, 65):
        for slot in sorted({0, count-1}):
            observed.clear()
            x = torch.randn(count, cfg.hidden_size, device="cuda").bfloat16()
            x[::3] = 0
            x[slot] = target
            # Read the real local gamma after it was consumed, before the frame disappears.
            import sys
            previous = sys.getprofile()
            def capture_gamma(frame, event, arg):
                if event == "return" and frame.f_code is backend.Cdna2MoE.forward.__code__:
                    observed["gamma"] = frame.f_locals["gamma"].clone()
            try:
                sys.setprofile(capture_gamma)
                value = model(x)[slot]
            finally:
                sys.setprofile(previous)
            logits, ids = observed["logits"][slot], observed["ids"][slot]
            assert torch.equal(ids, torch.argsort(logits.sigmoid()+model.gate.bias,
                               descending=True, stable=True)[:model.gate.topk])
            weights = torch.nn.functional.logsigmoid(logits[ids]).softmax(-1) * model.gate.route_scale
            assert torch.equal(observed["gamma"][slot], weights)
            current = (logits, ids, observed["gamma"][slot], value)
            if baseline is None:
                baseline = current
            for old, new in zip(baseline, current):
                assert torch.equal(old.view(torch.uint8), new.view(torch.uint8)), (count, slot)

pytestmark=pytest.mark.architecture
