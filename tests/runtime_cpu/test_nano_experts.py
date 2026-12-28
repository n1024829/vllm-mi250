"""Offline wave64 compilation and ordered MXFP4 interpreter checks."""

import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest


@pytest.mark.parametrize("k,n,repeat", [(768, 4096, 10), (4096, 768, 1)])
@pytest.mark.parametrize(
    "tile,paired,tiled,storage",
    [
        (8, False, False, 0),
        (16, False, False, 0),
        (32, False, False, 0),
        (16, True, False, 0),
        (8, True, True, 0),
        (16, True, True, 0),
        (32, True, True, 0),
    ],
)
def test_compile_experts(k, n, repeat, tile, paired, tiled, storage):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from vllm_cdna2.models.mistral5_nano.ordered_mx import _expert_four, _expert_pairs

    routes = dict(Owners="*i32", Slots="*i64") if paired else dict(Ids="*i32")
    signature = dict(X="*bf16", W="*u8", S="*u8", **routes, Y="*bf16")
    aligned = {(i,): [["tt.divisibility", 16]] for i in range(len(signature))}
    for attrs in ({}, aligned):
        compiled = triton.compile(
            ASTSource(
                fn=_expert_pairs if paired else _expert_four,
                signature=signature,
                attrs=attrs,
                constexprs=dict(K=k, N=n, REPEAT=repeat, B=tile, TILED=tiled, STORAGE=storage),
            ),
            target=GPUTarget("hip", "gfx90a", 64),
            options=dict(num_warps=1, num_stages=1, enable_fp_fusion=False),
        )
        assert compiled.asm["hsaco"]
        asm = compiled.asm["amdgcn"]
        stats = dict(re.findall(r"\.(\w+_count):\s+(\d+)", asm))
        print(k, n, tile, paired, tiled, "aligned" if attrs else "generic", stats)
        assert ".amdhsa_private_segment_fixed_size 0" in asm
        assert ".amdhsa_group_segment_fixed_size 0" in asm
        assert stats["vgpr_spill_count"] == stats["sgpr_spill_count"] == "0"


def test_projector_switches_conflict():
    from vllm_cdna2.models.mistral5_nano.ordered_mx import projector

    with pytest.raises(ValueError, match="conflicts with Petit"):
        projector(experts=True, four=True, tiles=(32, 32), expert_tile=8)
    with pytest.raises(ValueError, match="conflicts with Petit"):
        projector(experts=True, four=True, tiles=(32, 32), single=(16, 8), expert_tile=32)
    with pytest.raises(ValueError, match="four-way"):
        projector(experts=True, four=False, expert_tile=8)
    with pytest.raises(ValueError, match="four-way"):
        projector(experts=True, four=False, reuse=True)


@pytest.mark.parametrize(
    "bad",
    [
        "not_tuple",
        "owners_dtype",
        "slots_dtype",
        "owners_shape",
        "slots_shape",
        "owners_device",
        "slots_device",
        "owners_contiguous",
        "slots_contiguous",
    ],
)
def test_sorted_route_metadata_guards(bad):
    import torch

    from vllm_cdna2.models.mistral5_nano import ordered_mx

    rows, n, k = 17, 16, 32
    meta = torch.device("meta")
    owners = torch.empty((rows * 10,), dtype=torch.int32, device=meta)
    slots = torch.empty((rows * 10,), dtype=torch.int64, device=meta)
    routing = (owners, slots)
    if bad == "not_tuple":
        routing = torch.empty((rows * 10,), dtype=torch.int32, device=meta)
    elif bad == "owners_dtype":
        routing = (owners.to(torch.int64), slots)
    elif bad == "slots_dtype":
        routing = (owners, slots.to(torch.int32))
    elif bad == "owners_shape":
        routing = (owners[:-1], slots)
    elif bad == "slots_shape":
        routing = (owners, slots[:-1])
    elif bad == "owners_device":
        routing = (torch.empty((rows * 10,), dtype=torch.int32), slots)
    elif bad == "slots_device":
        routing = (owners, torch.empty((rows * 10,), dtype=torch.int64))
    elif bad == "owners_contiguous":
        routing = (torch.empty((rows * 20,), dtype=torch.int32, device=meta)[::2], slots)
    elif bad == "slots_contiguous":
        routing = (owners, torch.empty((rows * 20,), dtype=torch.int64, device=meta)[::2])
    run = ordered_mx.projector(
        experts=True,
        four=True,
        max_rows=512,
        reuse=True,
        expert_tile=16,
        expert_dispatch=Counter(),
    )
    x = torch.empty((rows, k), dtype=torch.bfloat16, device=meta)
    w = torch.empty((512, n, k // 2), dtype=torch.uint8, device=meta)
    s = torch.empty((512, n, k // 32), dtype=torch.uint8, device=meta)
    ids = torch.empty((rows, 10), dtype=torch.int32, device=meta)
    out = torch.empty((rows * 10, n), dtype=torch.bfloat16, device=meta)
    with patch.object(torch.Tensor, "is_cuda", True), patch.object(ordered_mx, "_expert_pairs") as kernel:
        with pytest.raises(ValueError, match="Invalid sorted expert routes"):
            run(x, w, s, ids, out, "packed", repeat=10, routing=routing)
        kernel.__getitem__.assert_not_called()


def test_sorted_route_metadata_accepts_valid_contract():
    import torch

    from vllm_cdna2.models.mistral5_nano import ordered_mx

    rows, n, k = 17, 16, 32
    meta = torch.device("meta")
    owners = torch.empty((rows * 10,), dtype=torch.int32, device=meta)
    slots = torch.empty((rows * 10,), dtype=torch.int64, device=meta)
    run = ordered_mx.projector(
        experts=True,
        four=True,
        max_rows=512,
        reuse=True,
        expert_tile=16,
        expert_dispatch=Counter(),
    )
    x = torch.empty((rows, k), dtype=torch.bfloat16, device=meta)
    w = torch.empty((512, n, k // 2), dtype=torch.uint8, device=meta)
    s = torch.empty((512, n, k // 32), dtype=torch.uint8, device=meta)
    ids = torch.empty((rows, 10), dtype=torch.int32, device=meta)
    out = torch.empty((rows * 10, n), dtype=torch.bfloat16, device=meta)
    with patch.object(torch.Tensor, "is_cuda", True), patch.object(ordered_mx, "_expert_pairs") as kernel:
        run(x, w, s, ids, out, "packed", repeat=10, routing=(owners, slots))
        kernel.__getitem__.assert_called_once_with((rows * 10, n // 16))


@pytest.mark.parametrize(
    "flags,match,spec",
    [
        (
            {
                "VLLM_CDNA2_NANO_EXPERT_TILE": "8",
                "VLLM_CDNA2_NANO_PETIT_W1": "32",
                "VLLM_CDNA2_NANO_PETIT_W2": "32",
            },
            "conflicts with Petit",
            1,
        ),
        ({"VLLM_CDNA2_NANO_SINGLE": "32/8"}, "requires W1/W2", 1),
        ({"VLLM_CDNA2_NANO_MXFP4_STREAM": "yes"}, "MXFP4_STREAM", 1),
        (
            {"VLLM_CDNA2_NANO_MXFP4_STREAM": "1", "VLLM_CDNA2_NANO_PETIT_W1": "8"},
            "default Petit",
            1,
        ),
        (
            {
                "VLLM_CDNA2_NANO_MXFP4_STREAM": "1",
                "VLLM_CDNA2_NANO_PETIT_W1": "32",
                "VLLM_CDNA2_NANO_PETIT_W2": "32",
                "VLLM_CDNA2_NANO_SINGLE": "32/8",
            },
            "default Petit",
            1,
        ),
        (
            {"VLLM_CDNA2_NANO_MXFP4_STREAM": "1", "VLLM_CDNA2_NANO_EXPERT_REUSE": "1"},
            "default expert",
            1,
        ),
        (
            {"VLLM_CDNA2_NANO_MXFP4_STREAM": "1", "VLLM_CDNA2_NANO_EXPERT_TILE": "8"},
            "default expert",
            1,
        ),
        (
            {"VLLM_CDNA2_NANO_MXFP4_STREAM": "1", "VLLM_CDNA2_NANO_MXFP4_FP16": "1"},
            "MXFP4_FP16",
            1,
        ),
        (
            {"VLLM_CDNA2_NANO_MXFP4_STREAM": "1", "VLLM_CDNA2_NANO_MXFP4_INT8": "1"},
            "MXFP4_INT8",
            1,
        ),
        (
            {
                "VLLM_CDNA2_NANO_MXFP4_STREAM": "1",
                "VLLM_CDNA2_NANO_GRAPH_4K": "1",
                "VLLM_CDNA2_NANO_CONV_SILU": "1",
            },
            "fusion",
            0,
        ),
    ],
)
def test_layout_conflict_before_bank_construction(monkeypatch, flags, match, spec):
    import torch

    from vllm_cdna2.models.mistral5_nano import integration

    for key in (
        "VLLM_CDNA2_NANO_4K",
        "VLLM_CDNA2_NANO_PREFILL_4K",
        "VLLM_CDNA2_NANO_GRAPH_4K",
        "VLLM_CDNA2_NANO_EXPERT_TILE",
        "VLLM_CDNA2_NANO_EXPERT_REUSE",
        "VLLM_CDNA2_NANO_PETIT_W1",
        "VLLM_CDNA2_NANO_PETIT_W2",
        "VLLM_CDNA2_NANO_SINGLE",
        "VLLM_CDNA2_NANO_CONV_SILU",
        "VLLM_CDNA2_NANO_GATED_RMS",
        "VLLM_CDNA2_NANO_MXFP4_STREAM",
        "VLLM_CDNA2_NANO_MXFP4_FP16",
        "VLLM_CDNA2_NANO_MXFP4_INT8",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("VLLM_CDNA2_NANO_4K", "1")
    for key, value in flags.items():
        monkeypatch.setenv(key, value)
    cfg = NS(
        model_config=NS(enforce_eager=True, dtype=torch.bfloat16, max_model_len=4096),
        cache_config=NS(enable_prefix_caching=False, use_replayssm=False),
        parallel_config=NS(
            pipeline_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            enable_expert_parallel=False,
        ),
        num_speculative_tokens=spec,
        scheduler_config=NS(max_num_batched_tokens=512, max_num_seqs=2),
        device_config=NS(device="cuda"),
        compilation_config=NS(static_forward_context={}),
    )
    monkeypatch.setattr(torch.version, "hip", "test")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *_: NS(gcnArchName="gfx90a:sramecc+"))
    monkeypatch.setattr(integration, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(integration, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        integration, "Bank", lambda *args, **kwargs: pytest.fail("Bank allocated before validation")
    )
    with pytest.raises(ValueError, match=match):
        integration.CDNA2NanoForCausalLM(vllm_config=cfg)


def test_stream_requires_candidate_before_bank(monkeypatch):
    import torch

    from vllm_cdna2.models.mistral5_nano import integration

    for key in (
        "VLLM_CDNA2_NANO_4K",
        "VLLM_CDNA2_NANO_PREFILL_4K",
        "VLLM_CDNA2_NANO_GRAPH_4K",
        "VLLM_CDNA2_NANO_MXFP4_STREAM",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("VLLM_CDNA2_NANO_MXFP4_STREAM", "1")
    cfg = NS(
        model_config=NS(enforce_eager=True, dtype=torch.bfloat16, max_model_len=4096),
        cache_config=NS(enable_prefix_caching=False, use_replayssm=False),
        parallel_config=NS(
            pipeline_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            enable_expert_parallel=False,
        ),
        num_speculative_tokens=0,
        scheduler_config=NS(max_num_batched_tokens=512, max_num_seqs=2),
        device_config=NS(device="cuda"),
        compilation_config=NS(static_forward_context={}),
    )
    monkeypatch.setattr(torch.version, "hip", "test")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *_: NS(gcnArchName="gfx90a:sramecc+"))
    monkeypatch.setattr(integration, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(integration, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        integration, "Bank", lambda *args, **kwargs: pytest.fail("Bank allocated before validation")
    )
    with pytest.raises(ValueError, match="ordered 4K target"):
        integration.CDNA2NanoForCausalLM(vllm_config=cfg)


def test_expert_interpreter():
    helper = Path(__file__).parents[1] / "helpers" / "nano_experts.py"
    subprocess.run(
        [sys.executable, str(helper)], env={**os.environ, "TRITON_INTERPRET": "1"}, check=True, timeout=180
    )
