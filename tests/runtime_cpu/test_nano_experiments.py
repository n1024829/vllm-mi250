"""Offline gfx90a compilation, interpreters and model contracts for experiments."""

import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest


def compile_kernel(fn, signature, constants, options, *, aligned):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    attrs = {(i,): [["tt.divisibility", 16]] for i in range(len(signature))} if aligned else {}
    compiled = triton.compile(
        ASTSource(fn=fn, signature=signature, constexprs=constants, attrs=attrs),
        target=GPUTarget("hip", "gfx90a", 64),
        options=options,
    )
    assert compiled.asm["hsaco"]
    asm = compiled.asm["amdgcn"]
    stats = dict(re.findall(r"\.(\w+_count):\s+(\d+)", asm))
    assert ".amdhsa_private_segment_fixed_size 0" in asm
    assert ".amdhsa_group_segment_fixed_size 0" in asm
    assert stats["vgpr_spill_count"] == stats["sgpr_spill_count"] == "0"
    assert int(stats["vgpr_count"]) > 0


@pytest.mark.parametrize("aligned", [False, True])
def test_compile_experiment_kernels_gfx90a(aligned):
    from vllm_cdna2.models.mistral5_nano import ordered_mv, ordered_router_fused, ordered_writer

    compile_kernel(
        ordered_router_fused._route,
        dict(Logits="*fp32", Bias="*fp32", Gains="*fp32", Ids="*i32"),
        dict(
            HIGH=ordered_router_fused._HIGH,
            LOW=ordered_router_fused._LOW,
            POLY=ordered_router_fused._POLY,
        ),
        ordered_router_fused.OPTIONS,
        aligned=aligned,
    )
    for update in ("*fp32", "*bf16"):
        for expanded in (False, True):
            compile_kernel(
                ordered_writer.residual_write,
                dict(Streams="*bf16", Update=update, Gains="*fp32", Out="*bf16"),
                dict(BLOCK=256, EXPANDED=expanded),
                ordered_writer.OPTIONS,
                aligned=aligned,
            )
    compile_kernel(
        ordered_mv.ordered_mv,
        dict(X="*u16", W="*u16", Y="*fp32", M="i32"),
        dict(K=3072),
        dict(num_warps=1, num_stages=1, enable_fp_fusion=False),
        aligned=aligned,
    )


@pytest.mark.parametrize(
    "helper",
    ["nano_router_fused.py", "nano_writer.py", "nano_stack.py"],
)
def test_experiment_interpreters(helper):
    path = Path(__file__).parents[1] / "helpers" / helper
    subprocess.run(
        [sys.executable, str(path)],
        env={**os.environ, "TRITON_INTERPRET": "1"},
        timeout=300,
        check=True,
    )


@pytest.mark.parametrize(
    "extra,match",
    [
        ({"VLLM_CDNA2_NANO_CONV_SILU": "1"}, "fusion disabled"),
        ({"VLLM_CDNA2_NANO_FUSED_ROUTER": "1"}, "independent"),
        ({"VLLM_CDNA2_NANO_PETIT_W1": "32", "VLLM_CDNA2_NANO_PETIT_W2": "32"}, "layout"),
    ],
)
def test_integration_rejects_experiment_flags_before_bank(monkeypatch, extra, match):
    from vllm_cdna2.models.mistral5_nano import integration

    for key in (
        "VLLM_CDNA2_NANO_4K",
        "VLLM_CDNA2_NANO_PREFILL_4K",
        "VLLM_CDNA2_NANO_GRAPH_4K",
        "VLLM_CDNA2_NANO_CONV_SILU",
        "VLLM_CDNA2_NANO_GATED_RMS",
        "VLLM_CDNA2_NANO_STACK_GDP",
        "VLLM_CDNA2_NANO_FUSED_ROUTER",
        "VLLM_CDNA2_NANO_FUSED_WRITER",
        "VLLM_CDNA2_NANO_EXPERT_TILE",
        "VLLM_CDNA2_NANO_EXPERT_REUSE",
        "VLLM_CDNA2_NANO_PETIT_W1",
        "VLLM_CDNA2_NANO_PETIT_W2",
        "VLLM_CDNA2_NANO_SINGLE",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("VLLM_CDNA2_NANO_4K", "1")
    monkeypatch.setenv("VLLM_CDNA2_NANO_GRAPH_4K", "1")
    monkeypatch.setenv("VLLM_CDNA2_NANO_STACK_GDP", "1")
    for key, value in extra.items():
        monkeypatch.setenv(key, value)
    cfg = NS(
        model_config=NS(enforce_eager=True, dtype=__import__("torch").bfloat16, max_model_len=4096),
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
    import torch

    monkeypatch.setattr(torch.version, "hip", "test")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *_: NS(gcnArchName="gfx90a:sramecc+"))
    monkeypatch.setattr(integration, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(integration, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        integration, "Bank", lambda *args, **kwargs: pytest.fail("Bank allocated before validation")
    )
    with pytest.raises(ValueError, match=match):
        integration.CDNA2NanoForCausalLM(vllm_config=cfg)
