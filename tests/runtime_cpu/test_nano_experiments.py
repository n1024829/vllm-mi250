"""Offline gfx90a compilation, interpreters and model contracts for the router experiment."""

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
def test_compile_router_kernel_gfx90a(aligned):
    from vllm_cdna2.models.mistral5_nano import ordered_router_fused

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


def test_router_interpreter():
    path = Path(__file__).parents[1] / "helpers" / "nano_router_fused.py"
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
        ({"VLLM_CDNA2_NANO_CONV_SILU": "1", "VLLM_CDNA2_NANO_GATED_RMS": "1"}, "prefill profile"),
        ({"VLLM_CDNA2_NANO_MXFP4_STREAM": "1"}, "MXFP4 stream"),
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
        "VLLM_CDNA2_NANO_FUSED_ROUTER",
        "VLLM_CDNA2_NANO_MXFP4_STREAM",
        "VLLM_CDNA2_NANO_MXFP4_FP16",
        "VLLM_CDNA2_NANO_MXFP4_INT8",
        "VLLM_CDNA2_NANO_EXPERT_TILE",
        "VLLM_CDNA2_NANO_EXPERT_REUSE",
        "VLLM_CDNA2_NANO_PETIT_W1",
        "VLLM_CDNA2_NANO_PETIT_W2",
        "VLLM_CDNA2_NANO_SINGLE",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("VLLM_CDNA2_NANO_4K", "1")
    monkeypatch.setenv("VLLM_CDNA2_NANO_GRAPH_4K", "1")
    monkeypatch.setenv("VLLM_CDNA2_NANO_FUSED_ROUTER", "1")
    for key, value in extra.items():
        monkeypatch.setenv(key, value)
    import torch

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
    with pytest.raises(ValueError, match=match):
        integration.CDNA2NanoForCausalLM(vllm_config=cfg)


def test_router_actual_modules_fused_fallback(monkeypatch):
    from unittest.mock import patch

    import torch

    from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
    from vllm_cdna2.models.mistral5_nano import (
        model,
        ordered_fp32,
        ordered_panel,
        ordered_router,
        ordered_router_fused,
    )
    from vllm_cdna2.models.mistral5_nano.decode_experiments import ExperimentDispatch

    counts = {"logits": 0, "fused": 0, "control": 0}

    def fake_logits(x, weight):
        counts["logits"] += 1
        return torch.zeros((1, 512), dtype=torch.float32)

    def fake_fused(score, bias):
        counts["fused"] += 1
        return torch.zeros((1, 10), dtype=torch.float32), torch.zeros((1, 10), dtype=torch.int32)

    def fake_control(score, bias, *, vector_exp=False):
        counts["control"] += 1
        return torch.zeros((1, 10), dtype=torch.float32), torch.zeros((1, 10), dtype=torch.int32)

    monkeypatch.setattr(ordered_panel, "router_logits", fake_logits)
    monkeypatch.setattr(ordered_router_fused, "launch", fake_fused)
    monkeypatch.setattr(ordered_router, "ordered_route", fake_control)

    class Bank:
        serial_projections = True
        tp = 1

        def __init__(self, ordered):
            self.ordered = ordered

        def __getitem__(self, key):
            if key.endswith("gate.weight"):
                return torch.zeros((512, 3072), dtype=cpu.BF)
            if key.endswith("router_biases"):
                return torch.zeros(512, dtype=torch.float32)
            return torch.ones(768, dtype=cpu.BF)

        def linear(self, x, name, activate=False):
            if name.endswith("routed_expert_down_proj"):
                return torch.zeros((len(x), 768), dtype=cpu.BF)
            return torch.zeros((len(x), 3072), dtype=cpu.BF)

        def partial(self, x, ids, gains, prefix):
            return x.float()

    dispatch = ExperimentDispatch(router=True)
    bank = Bank(NS(experiments=dispatch, rms=ordered_fp32.rms))
    shortcut = torch.zeros((1, 3072), dtype=cpu.BF)

    def body():
        result = None
        for _ in range(28):
            result = model.routed(bank, "layers.0.", shortcut, lambda x: x)
        return result

    with patch.object(torch.Tensor, "is_cuda", True):
        dispatch.forward(body, capture=False)
        assert counts == {"logits": 28, "fused": 28, "control": 0}
        model.routed(bank, "layers.0.", shortcut, lambda x: x)
        assert counts == {"logits": 29, "fused": 28, "control": 1}
        model.routed(Bank(NS(rms=ordered_fp32.rms)), "layers.0.", shortcut, lambda x: x)
        assert counts == {"logits": 30, "fused": 28, "control": 2}


def test_ordered_actual_module_experiment_objects(monkeypatch):
    import torch

    from vllm_cdna2.models.mistral5_nano import candidate, ordered_mx
    from vllm_cdna2.models.mistral5_nano.decode_experiments import ExperimentDispatch

    keys = (
        *candidate.EXPERIMENT_FLAGS,
        *candidate.FUSION_FLAGS,
        "VLLM_CDNA2_NANO_4K",
        "VLLM_CDNA2_NANO_GRAPH_4K",
        "VLLM_CDNA2_NANO_PREFILL_4K",
        "VLLM_CDNA2_NANO_PETIT_W1",
        "VLLM_CDNA2_NANO_PETIT_W2",
        "VLLM_CDNA2_NANO_SINGLE",
        "VLLM_CDNA2_NANO_EXPERT_TILE",
        "VLLM_CDNA2_NANO_EXPERT_REUSE",
    )
    for key in keys:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("VLLM_CDNA2_NANO_4K", "1")
    monkeypatch.setenv("VLLM_CDNA2_NANO_GRAPH_4K", "1")
    monkeypatch.setattr(torch.backends.cpu, "get_cpu_capability", lambda: "AVX2")

    def fake_tables(instance, values, *, convolution="native", reference_tail=False):
        instance.convolution = convolution
        instance.divide_readout = False
        instance.writer = {f"k{index}": object() for index in range(72)}
        instance.decay = {f"d{index}": object() for index in range(32)}

    monkeypatch.setattr(candidate.Tables, "__init__", fake_tables)
    monkeypatch.setattr(ordered_mx, "projector", lambda **kwargs: object())
    bank = NS(draft=False, tp=1, tiles=(0, 0), values={}, device="cpu")
    off = candidate.Ordered(bank, prefill=False)
    assert not hasattr(off, "experiments")
    monkeypatch.setenv("VLLM_CDNA2_NANO_FUSED_ROUTER", "1")
    enabled = candidate.Ordered(bank, prefill=False)
    assert isinstance(enabled.experiments, ExperimentDispatch)
    assert enabled.experiments.receipt() == {
        "router": True,
        "expected": {"router": 28},
        "warmups": 0,
        "captures": 0,
        "replays": 0,
        "calls": {"router": 0},
        "active": False,
        "failed": False,
    }
    monkeypatch.setenv("VLLM_CDNA2_NANO_FUSED_ROUTER", "0")
    rolled_back = candidate.Ordered(bank, prefill=False)
    assert not hasattr(rolled_back, "experiments")
