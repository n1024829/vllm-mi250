"""Offline gfx90a compilation and CPU execution of the prefill kernels."""

import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest


@pytest.mark.parametrize(
    "flag,base,depth,draft,valid",
    [
        (None, "1", 0, False, True),
        ("0", "1", 1, False, True),
        ("1", "1", 0, False, True),
        ("1", "0", 0, False, False),
        ("true", "0", 0, False, False),
        ("", "1", 0, False, False),
        ("1", "1", 1, False, False),
        ("1", "1", 0, True, False),
    ],
)
def test_prefill_model_contract(monkeypatch, flag, base, depth, draft, valid):
    import torch

    from vllm_cdna2.models.mistral5_nano import candidate
    from vllm_cdna2.models.mistral5_nano import integration as api

    key = "VLLM_CDNA2_NANO_PREFILL_4K"
    monkeypatch.setenv("VLLM_CDNA2_NANO_4K", base)
    monkeypatch.delenv(key, raising=False)
    if flag is not None:
        monkeypatch.setenv(key, flag)
    monkeypatch.setattr(api, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(api, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: NS(gcnArchName="gfx90a"))
    cfg = NS(
        model_config=NS(enforce_eager=True, dtype=torch.bfloat16, max_model_len=4096),
        cache_config=NS(enable_prefix_caching=False, use_replayssm=False),
        parallel_config=NS(
            pipeline_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            enable_expert_parallel=False,
        ),
        num_speculative_tokens=depth,
        scheduler_config=NS(max_num_batched_tokens=512, max_num_seqs=2),
        device_config=NS(device="cuda"),
        compilation_config=NS(static_forward_context={}),
    )
    if not valid:
        model = api.CDNA2NanoMTP if draft else api.CDNA2NanoForCausalLM
        monkeypatch.setattr(api, "Bank", lambda *args: pytest.fail("Allocated before validation"))
        with pytest.raises(ValueError, match="Nano prefill|NANO_PREFILL"):
            model(vllm_config=cfg)
        return

    class Bank:
        def load(self, weights):
            pass

        def __getitem__(self, name):
            return torch.zeros(1, 1)

    monkeypatch.setattr(api, "Bank", lambda *args: Bank())
    monkeypatch.setattr(candidate, "Ordered", lambda bank, *, prefill: NS(prefill=prefill))
    target = api.CDNA2NanoForCausalLM(vllm_config=cfg)
    # Weight loading must use the validated setting, even after an environment change.
    monkeypatch.setenv(key, "0" if flag == "1" else "1")
    target.load_weights([])
    assert target.model.ordered.prefill is (flag == "1")


@pytest.mark.parametrize("width", [64, 128, 256, 512, 1024, 2048])
def test_compile_prefill_attention(width):
    from vllm_cdna2.models.mistral5_nano.prefill_attention import _product, _unpack

    for score in (True, False):
        compile_kernel(
            _unpack,
            dict(
                KV="*u8",
                Blocks="*i64",
                Offsets="*i64",
                Lengths="*i32",
                Lut="*fp32",
                Scratch="*fp32",
                stride="i32",
            ),
            N=width,
            KEY=score,
        )
        compile_kernel(
            _product,
            dict(
                A="*bf16" if score else "*fp32", B="*fp32", Out="*fp32" if score else "*bf16", Lengths="*i32"
            ),
            N=width,
            SCORE=score,
        )


def test_compile_prefill_gdp():
    from vllm_cdna2.models.mistral5_nano.prefill import _chunk

    compile_kernel(
        _chunk,
        dict(
            M="*fp32",
            Q="*fp32",
            K="*fp32",
            V="*bf16",
            Beta="*fp32",
            Decay="*fp32",
            Y="*bf16",
            Final="*fp32",
            T="i32",
        ),
    )


def compile_kernel(fn, signature, **constants):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from vllm_cdna2.models.mistral5_nano.ordered_device import OPTS

    # Include aligned pointers with a 504-token tail as well as T=512
    # or the packed page stride divisible by 16.
    pointers = sum(t.startswith("*") for t in signature.values())
    for count in sorted({0, pointers, len(signature)}):
        attrs = {(i,): [["tt.divisibility", 16]] for i in range(count)}
        compiled = triton.compile(
            ASTSource(fn=fn, signature=signature, constexprs=constants, attrs=attrs),
            target=GPUTarget("hip", "gfx90a", 64),
            options=OPTS,
        )
        assert compiled.asm["hsaco"]
        fields = dict(re.findall(r"^\s+(?:-\s+)?\.(\w+):\s+(\d+)$", compiled.asm["amdgcn"], re.MULTILINE))
        registers = {k: v for k, v in fields.items() if k.endswith("gpr_count")}
        print(fn.__name__, constants, count, "aligned arguments", registers)
        assert fields["wavefront_size"] == "64"
        assert fields["private_segment_fixed_size"] == "0"
        assert fields["sgpr_spill_count"] == fields["vgpr_spill_count"] == "0"


def test_prefill_interpreter():
    path = Path(__file__).parents[1] / "helpers" / "nano_prefill_4k.py"
    subprocess.run(
        [sys.executable, str(path)], env={**os.environ, "TRITON_INTERPRET": "1"}, timeout=150, check=True
    )


@pytest.mark.parametrize("rows,block", [(1, None), (4, None), (5, 16), (64, 16), (256, 32)])
def test_ordered_tp2_keeps_grouped_expert_prefill(monkeypatch, rows, block):
    from importlib import import_module

    from vllm_cdna2.models.mistral5_nano.weights import Bank

    module = import_module("vllm.model_executor.layers.fused_moe.moe_align_block_size")
    ids = list(range(rows))
    monkeypatch.setattr(
        module, "moe_align_block_size", lambda x, b, n, pad_sorted_ids: (x, b, n, pad_sorted_ids)
    )
    target = NS(tp=2, ordered=NS(expert_routes=lambda _: "tp1"))
    result = Bank.expert_routing(target, ids)
    assert result == ((ids, block, 512, True) if block else None)
    target.tp = 1
    assert Bank.expert_routing(target, ids) == "tp1"
