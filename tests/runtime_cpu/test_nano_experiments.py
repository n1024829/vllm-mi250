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


def test_writer_actual_module_fused_fallback(monkeypatch):
    from unittest.mock import patch

    import torch

    from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
    from vllm_cdna2.models.mistral5_nano import ordered_fp32, ordered_writer
    from vllm_cdna2.models.mistral5_nano.decode_experiments import ExperimentDispatch
    from vllm_cdna2.models.mistral5_nano.ordered_experiment import Tables

    calls = []

    def fake_launch(streams, update, gains):
        calls.append((tuple(streams.shape), update.dtype))
        return ordered_fp32.write(streams, update, gains)

    monkeypatch.setattr(ordered_writer, "launch", fake_launch)
    write_logit = torch.tensor([-4.65625, -3.5, -2.25])
    retention_logit = torch.tensor([-5.3125, -4.0, -3.0])
    tables = Tables({"probe": write_logit}, convolution="vector")
    tables.writer["z"] = ordered_fp32.coefficients(write_logit, retention_logit)
    assert not hasattr(tables, "experiments")
    streams = torch.ones((1, 3, 3072), dtype=cpu.BF)
    update = torch.full((1, 3072), 0.5, dtype=cpu.BF)
    recorded = []
    tables.evidence = NS(record_residual=lambda key, result: recorded.append((key, result)))
    dispatch = ExperimentDispatch(writer=True)
    tables.experiments = dispatch

    def body():
        result = None
        for _ in range(72):
            result = tables.write(streams, update, None, "z", 0.1)
        return result

    expected = ordered_fp32.write(streams, update, tables.writer["z"])
    with patch.object(torch.Tensor, "is_cuda", True):
        result = dispatch.forward(body, capture=False)
    assert torch.equal(result, expected)
    assert len(calls) == 72 and dispatch.calls["writer"] == 72
    assert len(recorded) == 72
    before = len(calls)
    assert torch.equal(tables.write(streams, update, None, "z", 0.1), expected)
    assert len(calls) == before
    off = Tables({"probe": write_logit}, convolution="vector")
    off.writer["z"] = ordered_fp32.coefficients(write_logit, retention_logit)
    assert not hasattr(off, "experiments")
    assert torch.equal(off.write(streams, update, None, "z", 0.1), expected)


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


def test_stack_actual_modules_window_fallback(monkeypatch):
    from unittest.mock import patch

    import torch

    from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
    from vllm_cdna2.models.mistral5_nano import ordered_device, ordered_fp32, ordered_stack
    from vllm_cdna2.models.mistral5_nano.decode_experiments import ExperimentDispatch
    from vllm_cdna2.models.mistral5_nano.ordered_experiment import Tables

    a = "layers.0.attention."
    tables = object.__new__(Tables)
    tables.convolution = "vector"
    tables.divide_readout = True
    tables.gate = torch.ones(65536, dtype=torch.float32)
    tables.beta = torch.ones((65536, 72), dtype=torch.float32)
    tables.beta_column = torch.arange(72)
    tables.decay = {a: torch.ones((65536, 24), dtype=torch.float32)}
    tables.head = torch.arange(24)
    tables.writer = {}
    stack_calls = []
    marker = object()
    tables.gdp_stack = {a: marker}

    def fake_project(x, weight):
        stack_calls.append((tuple(x.shape), weight is marker))
        return (
            torch.zeros((1, 3072), dtype=cpu.BF),
            torch.zeros((1, 9216), dtype=cpu.BF),
            torch.zeros((1, 4608), dtype=cpu.BF),
            torch.zeros((1, 72), dtype=cpu.BF),
            torch.zeros((1, 24), dtype=cpu.BF),
            torch.zeros((1, 1536), dtype=cpu.BF),
        )

    monkeypatch.setattr(ordered_stack, "project", fake_project)
    monkeypatch.setattr(ordered_device, "rms", ordered_fp32.rms)

    def fake_recurrent(state, q, k, v, beta, decay, *, divide=False, snapshots=None):
        return torch.zeros((24, 64), dtype=cpu.BF), state

    monkeypatch.setattr(ordered_device, "recurrent", fake_recurrent)
    kernel_parts = {
        a + "q_conv1d.weight": torch.zeros((3072, 4), dtype=cpu.BF),
        a + "k_conv1d.weight": torch.zeros((9216, 4), dtype=cpu.BF),
        a + "v_conv1d.weight": torch.zeros((4608, 4), dtype=cpu.BF),
    }
    linear_calls = []

    class LinearBank:
        def __getitem__(self, key):
            if key in kernel_parts:
                return kernel_parts[key]
            if key.endswith("o_norm.weight"):
                return torch.ones(1536, dtype=cpu.BF)
            raise KeyError(key)

        def linear(self, x, name):
            linear_calls.append(name)
            sizes = {
                a + "wo": 3072,
                a + "wq": 3072,
                a + "wk": 9216,
                a + "wv": 4608,
                a + "w_beta": 72,
                a + "w_decay": 24,
                a + "wo_gate": 1536,
            }
            return torch.zeros((len(x), sizes[name]), dtype=cpu.BF)

    dispatch = ExperimentDispatch(stack=True)
    dispatch.set_resource(
        "stack",
        {"layers": 1, "rows": 18528, "per_layer_bytes": 1, "total_bytes": 1, "peak_bytes": 1},
    )
    tables.experiments = dispatch
    bank = LinearBank()
    x = torch.zeros((1, 3072), dtype=cpu.BF)
    conv = torch.zeros((3, 16896), dtype=cpu.BF)
    state = torch.zeros((24, 64, 128), dtype=torch.float32)

    def body():
        result = None
        for _ in range(32):
            result = tables.window(bank, a, x, conv, state)
        return result

    with patch.object(torch.Tensor, "is_cuda", True):
        result = dispatch.forward(body, capture=False)
        assert result[0].shape == (1, 3072)
        assert len(stack_calls) == 32 and dispatch.calls["stack"] == 32
        assert linear_calls == [a + "wo"] * 32
        linear_calls.clear()
        stack_calls.clear()
        tables.window(bank, a, x, conv, state)
        assert not stack_calls
        assert linear_calls == [
            a + "wq",
            a + "wk",
            a + "wv",
            a + "w_beta",
            a + "w_decay",
            a + "wo_gate",
            a + "wo",
        ]


def test_ordered_actual_module_experiment_objects(monkeypatch):
    import torch

    from vllm_cdna2.models.mistral5_nano import candidate, ordered_fp32, ordered_mx, ordered_stack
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
    monkeypatch.setattr(
        ordered_stack,
        "prepare",
        lambda values: (
            {"layers.0.attention.": object()},
            {
                "layers": 32,
                "rows": 18528,
                "per_layer_bytes": 18528 * 3072 * 2,
                "total_bytes": 32 * 18528 * 3072 * 2,
                "peak_bytes": None,
            },
        ),
    )
    bank = NS(draft=False, tp=1, tiles=(0, 0), values={}, device="cpu")
    off = candidate.Ordered(bank, prefill=False)
    assert not hasattr(off, "experiments") and not hasattr(off, "gdp_stack")
    monkeypatch.setenv("VLLM_CDNA2_NANO_STACK_GDP", "1")
    enabled = candidate.Ordered(bank, prefill=False)
    assert isinstance(enabled.experiments, ExperimentDispatch)
    assert enabled.experiments.stack and "layers.0.attention." in enabled.gdp_stack
    monkeypatch.setenv("VLLM_CDNA2_NANO_STACK_GDP", "0")
    monkeypatch.setenv("VLLM_CDNA2_NANO_FUSED_ROUTER", "1")
    router = candidate.Ordered(bank, prefill=False)
    assert router.experiments.router and not hasattr(router, "gdp_stack")
    monkeypatch.setenv("VLLM_CDNA2_NANO_FUSED_ROUTER", "0")
    rolled_back = candidate.Ordered(bank, prefill=False)
    assert not hasattr(rolled_back, "experiments")
    del ordered_fp32
