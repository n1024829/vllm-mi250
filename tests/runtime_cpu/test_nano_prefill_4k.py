"""Offline gfx90a compilation and CPU execution of the prefill kernels."""

import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest


@pytest.mark.parametrize(
    "flag,base,depth,draft,valid,limit",
    [
        (None, "1", 0, False, True, 4096),
        ("0", "1", 1, False, True, 4096),
        ("1", "1", 0, False, True, 4096),
        ("1", "0", 0, False, False, 4096),
        ("true", "0", 0, False, False, 4096),
        ("", "1", 0, False, False, 4096),
        ("1", "1", 1, False, False, 4096),
        ("1", "1", 0, True, False, 4096),
        ("0", "1", 0, False, True, 8192),
    ],
)
def test_prefill_model_contract(monkeypatch, flag, base, depth, draft, valid, limit):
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
    long_context = "VLLM_CDNA2_NANO_LONG_CONTEXT"
    monkeypatch.delenv(long_context, raising=False)
    if limit > 4096:
        cfg.model_config.max_model_len = limit
        cfg.scheduler_config.max_num_seqs = 1
        monkeypatch.setenv(long_context, str(limit))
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
    monkeypatch.delenv(long_context, raising=False)
    target.load_weights([])
    assert target.model.ordered.context_limit == target.context_limit == limit
    assert target.model.ordered.prefill is (flag == "1")


@pytest.mark.parametrize(
    "env,error",
    [
        (
            {"VLLM_CDNA2_NANO_4K": "1", "VLLM_CDNA2_NANO_PREFILL_4K": "other"},
            "NANO_PREFILL_4K",
        ),
        (
            {"VLLM_CDNA2_NANO_4K": "2"},
            "NANO_4K",
        ),
        (
            {"VLLM_CDNA2_NANO_4K": "0", "VLLM_CDNA2_NANO_PREFILL_4K": "1"},
            "NANO_4K=1",
        ),
    ],
)
def test_prefill_flags_fail_before_allocation(monkeypatch, env, error):
    import torch

    from vllm_cdna2.models.mistral5_nano import integration as api

    for key in (
        "VLLM_CDNA2_NANO_4K",
        "VLLM_CDNA2_NANO_PREFILL_4K",
    ):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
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
        num_speculative_tokens=0,
        scheduler_config=NS(max_num_batched_tokens=512, max_num_seqs=2),
        device_config=NS(device="cuda"),
        compilation_config=NS(static_forward_context={}),
    )
    monkeypatch.setattr(api, "Bank", lambda *args: pytest.fail("Allocated before validation"))
    with pytest.raises(ValueError, match=error):
        api.CDNA2NanoForCausalLM(vllm_config=cfg)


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


def test_attention_chunk_default_slicing_counts(monkeypatch):
    import torch

    from vllm_cdna2.models.mistral5_nano import prefill_attention as pa

    def exercise(rows, count):
        q = torch.arange(rows * 16 * 256, dtype=torch.float32).reshape(rows, 16, 256).bfloat16()
        ids = torch.full((rows, 2048), -1, dtype=torch.int32)
        pages = NS(draft=False, kv=torch.empty(2, 64, 528, dtype=torch.uint8))
        batch = NS(slots=range(rows), ends=torch.arange(1, rows + 1, dtype=torch.int32))
        lut = torch.zeros(256, dtype=torch.float32)
        slices = []
        calls = []
        size = min(64, rows)

        def locations(pages_, batch_, selection, start, width, *, packed=False):
            assert packed and width == count and pages_ is pages
            n = len(selection)
            slices.append((start, n))
            live = torch.arange(width, dtype=torch.int32)[None, :] < batch_.ends[start : start + n, None]
            return (
                torch.zeros(n, width, dtype=torch.long),
                torch.zeros(n, width, dtype=torch.long),
                torch.zeros(n, dtype=torch.bool),
                live,
            )

        def unpack(grid, kv, blocks, offsets, lengths, lut_, scratch, stride, width, key, **opts):
            n, groups, dim = grid
            assert blocks.shape == (n, width) and offsets.shape == (n, width)
            assert lengths.shape == (n,)
            assert groups == width // 16 and dim == 16
            assert scratch.shape == (size, width, 256)
            assert width == count
            calls.append(("unpack", key, n, groups, dim))

        def product(grid, A, B, Out, lengths, width, score, **opts):
            n, heads, cols = grid
            assert width == count and heads == 16
            if score:
                assert cols == count // 64 and A.shape == (n, 16, 256)
                assert B.shape == (size, count, 256) and Out.shape == (size, 16, count)
                Out.zero_()
                Out[:n, :, 0] = A[:, :, 0].float()
            else:
                assert cols == 4 and A.shape == (n, 16, count) and Out.shape == (n, 16, 256)
                Out.copy_(A[:, :, :1].to(torch.bfloat16).expand_as(Out))
            calls.append(("product", score, n, cols))

        monkeypatch.setattr(pa, "locations", locations)
        monkeypatch.setattr(
            pa,
            "_unpack",
            type("K", (), {"__getitem__": lambda self, g: lambda *a, **k: unpack(g, *a, **k)})(),
        )
        monkeypatch.setattr(
            pa,
            "_product",
            type("K", (), {"__getitem__": lambda self, g: lambda *a, **k: product(g, *a, **k)})(),
        )
        monkeypatch.setattr(
            pa, "vector_softmax", lambda scores, mask: scores.masked_fill(~mask[:, None, :], 0)
        )
        result = pa.attention_chunk(pages, batch, q, ids, count, lut)
        return result, slices, calls

    for rows, count in ((35, 64), (17, 128), (1, 64), (512, 2048)):
        result, slices, calls = exercise(rows, count)
        size = min(64, rows)
        assert slices == [(start, min(size, rows - start)) for start in range(0, rows, size)]
        assert all(
            call[0] == "unpack" and call[3] == count // 16 and call[4] == 16
            for call in calls
            if call[0] == "unpack"
        )
        assert all(call[3] == 4 for call in calls if call[0] == "product" and not call[1])
        assert result.shape == (rows, 16, 256)

    q = torch.zeros(1, 16, 256, dtype=torch.bfloat16)
    ids = torch.full((1, 2048), -1, dtype=torch.int32)
    pages = NS(draft=False, kv=torch.empty(1, 64, 528, dtype=torch.uint8))
    batch = NS(slots=range(1), ends=torch.tensor([1], dtype=torch.int32))
    lut = torch.zeros(256)
    with pytest.raises(TypeError, match="tile"):
        pa.attention_chunk(pages, batch, q, ids, 64, lut, tile=64)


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
