"""Offline gfx90a compilation, interpreter parity and dispatch contracts."""

import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest


@pytest.mark.parametrize(
    "env,error",
    [
        ({"VLLM_CDNA2_NANO_MXFP4_STREAM": "1", "VLLM_CDNA2_NANO_EXPERT_REUSE": "1"}, "expert layout"),
        ({"VLLM_CDNA2_NANO_MXFP4_GROUP": "1", "VLLM_CDNA2_NANO_PETIT_W1": "8"}, "Petit"),
        ({"VLLM_CDNA2_NANO_MXFP4_GROUP": "1", "VLLM_CDNA2_NANO_SINGLE": "32/8"}, "Petit"),
        ({"VLLM_CDNA2_NANO_MXFP4_STREAM": "1", "VLLM_CDNA2_NANO_EXPERT_TILE": "8"}, "expert layout"),
        ({"VLLM_CDNA2_NANO_MXFP4_STREAM": "1", "VLLM_CDNA2_NANO_MXFP4_FP16": "1"}, "FP16"),
        (
            {
                "VLLM_CDNA2_NANO_MXFP4_GROUP": "1",
                "VLLM_CDNA2_NANO_4K": "1",
                "VLLM_CDNA2_NANO_GRAPH_4K": "1",
                "VLLM_CDNA2_NANO_GATED_RMS": "1",
            },
            "fusion",
        ),
    ],
)
def test_ordered_rejects_new_flag_conflicts_before_tables(monkeypatch, env, error):
    import torch

    from vllm_cdna2.models.mistral5_nano import candidate

    for name in (
        candidate.MXFP4_STREAM,
        candidate.MXFP4_GROUP,
        "VLLM_CDNA2_NANO_EXPERT_TILE",
        "VLLM_CDNA2_NANO_EXPERT_REUSE",
        "VLLM_CDNA2_NANO_PETIT_W1",
        "VLLM_CDNA2_NANO_PETIT_W2",
        "VLLM_CDNA2_NANO_SINGLE",
        "VLLM_CDNA2_NANO_MXFP4_FP16",
        "VLLM_CDNA2_NANO_MXFP4_INT8",
        "VLLM_CDNA2_NANO_4K",
        "VLLM_CDNA2_NANO_GRAPH_4K",
        "VLLM_CDNA2_NANO_CONV_SILU",
        "VLLM_CDNA2_NANO_GATED_RMS",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(torch.backends.cpu, "get_cpu_capability", lambda: "AVX2")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    tiles = (
        (8, 0)
        if env.get("VLLM_CDNA2_NANO_PETIT_W1")
        else (32, 32)
        if env.get("VLLM_CDNA2_NANO_SINGLE")
        else (0, 0)
    )
    bank = SimpleNamespace(draft=False, tp=1, tiles=tiles, values={}, device="cpu")
    with pytest.raises(ValueError, match=error):
        candidate.Ordered(bank, prefill=False)


@pytest.mark.parametrize("name", ["stream", "groups"])
@pytest.mark.parametrize("k,n,repeat", [(768, 4096, 10), (4096, 768, 1)])
def test_compile_mxfp4_experiments(k, n, repeat, name):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from vllm_cdna2.models.mistral5_nano import ordered_mx

    fn = ordered_mx._expert_stream if name == "stream" else ordered_mx._expert_groups
    if name == "stream":
        signature = dict(X="*bf16", W="*u8", S="*u8", Ids="*i32", Y="*bf16")
    else:
        signature = dict(X="*bf16", W="*u8", S="*u8", Owners="*i32", Slots="*i64", Y="*bf16")
    constants = dict(K=k, N=n, REPEAT=repeat, B=16)
    aligned = {(i,): [["tt.divisibility", 16]] for i in range(len(signature))}
    for attrs in ({}, aligned):
        compiled = triton.compile(
            ASTSource(fn=fn, signature=signature, constexprs=constants, attrs=attrs),
            target=GPUTarget("hip", "gfx90a", 64),
            options=dict(num_warps=1, num_stages=1, enable_fp_fusion=False),
        )
        assert compiled.asm["hsaco"]
        asm = compiled.asm["amdgcn"]
        fields = dict(re.findall(r"^\s+(?:-\s+)?\.(\w+):\s+(\d+)$", asm, re.MULTILINE))
        print(name, k, n, repeat, "aligned" if attrs else "generic", fields)
        assert fields["wavefront_size"] == "64"
        assert fields["private_segment_fixed_size"] == "0"
        assert fields["group_segment_fixed_size"] == "0"
        assert fields["sgpr_spill_count"] == fields["vgpr_spill_count"] == "0"


def test_mxfp4_interpreter():
    path = Path(__file__).parents[1] / "helpers" / "nano_mxfp4_experiments.py"
    root = Path(__file__).resolve().parents[2]
    pythonpath = os.pathsep.join(filter(None, [str(root), os.environ.get("PYTHONPATH")]))
    subprocess.run(
        [sys.executable, str(path)],
        env={**os.environ, "TRITON_INTERPRET": "1", "PYTHONPATH": pythonpath},
        timeout=900,
        check=True,
    )


def test_projector_experiment_dispatch_and_guards():
    import torch

    from vllm_cdna2.models.mistral5_nano import ordered_mx

    counts = Counter()
    default = ordered_mx.projector(experts=True, four=True, max_rows=512, expert_dispatch=counts)
    meta = torch.device("meta")
    x = torch.empty((1, 768), dtype=torch.bfloat16, device=meta)
    w = torch.empty((512, 32, 384), dtype=torch.uint8, device=meta)
    s = torch.empty((512, 32, 24), dtype=torch.uint8, device=meta)
    ids = torch.empty((1, 10), dtype=torch.int32, device=meta)
    out = torch.empty((10, 32), dtype=torch.bfloat16, device=meta)
    with patch.object(torch.Tensor, "is_cuda", True), patch.object(ordered_mx, "_expert_four") as kernel:
        default(x, w, s, ids, out, "packed", repeat=10)
        kernel.__getitem__.assert_called_once_with((10, 2))
    assert counts == {"tile16": 1}

    counts = Counter()
    stream = ordered_mx.projector(experts=True, four=True, max_rows=512, expert_dispatch=counts, stream=True)
    with patch.object(torch.Tensor, "is_cuda", True), patch.object(ordered_mx, "_expert_stream") as kernel:
        stream(x, w, s, ids, out, "packed", repeat=10)
        kernel.__getitem__.assert_called_once_with((10, 2))
    assert counts == {"stream": 1}

    counts = Counter()
    fallback = ordered_mx.projector(
        experts=True, four=True, max_rows=512, expert_dispatch=counts, stream=True
    )
    short_w = torch.empty((512, 32, 48), dtype=torch.uint8, device=meta)
    short_s = torch.empty((512, 32, 3), dtype=torch.uint8, device=meta)
    short_x = torch.empty((1, 96), dtype=torch.bfloat16, device=meta)
    with patch.object(torch.Tensor, "is_cuda", True), patch.object(ordered_mx, "_expert_four") as kernel:
        fallback(short_x, short_w, short_s, ids, out, "packed", repeat=10)
        kernel.__getitem__.assert_called_once_with((10, 2))
    assert counts == {"tile16": 1}

    counts = Counter()
    grouped = ordered_mx.projector(experts=True, four=True, max_rows=512, expert_dispatch=counts, groups=True)
    rows = 2
    gx = torch.empty((rows, 768), dtype=torch.bfloat16, device=meta)
    gids = torch.empty((rows, 10), dtype=torch.int32, device=meta)
    gout = torch.empty((rows * 10, 32), dtype=torch.bfloat16, device=meta)
    owners = torch.empty((rows * 10,), dtype=torch.int32, device=meta)
    slots = torch.empty((rows * 10,), dtype=torch.int64, device=meta)
    with patch.object(torch.Tensor, "is_cuda", True), patch.object(ordered_mx, "_expert_groups") as kernel:
        grouped(gx, w, s, gids, gout, "packed", repeat=10, routing=(owners, slots))
        kernel.__getitem__.assert_called_once_with((rows * 10, 2))
    assert counts == {"groups": 1}
    with patch.object(torch.Tensor, "is_cuda", True):
        with pytest.raises(ValueError, match="sorted expert routes"):
            grouped(gx, w, s, gids, gout, "packed", repeat=10)
        with pytest.raises(ValueError, match="sorted expert routes"):
            grouped(gx, w, s, gids, gout, "packed", repeat=10, routing=(owners, slots[:-1]))

    both = ordered_mx.projector(
        experts=True, four=True, max_rows=512, expert_dispatch=Counter(), stream=True, groups=True
    )
    with patch.object(torch.Tensor, "is_cuda", True), patch.object(ordered_mx, "_expert_stream") as kernel:
        both(x, w, s, ids, out, "packed", repeat=10)
        kernel.__getitem__.assert_called_once_with((10, 2))

    for bad in (
        dict(experts=True, four=True, stream=True, tiles=(32, 32)),
        dict(experts=True, four=True, groups=True, single=(32, 8)),
        dict(experts=True, four=True, stream=True, reuse=True),
        dict(experts=True, four=True, groups=True, expert_tile=8),
        dict(experts=True, four=False, stream=True),
        dict(experts=True, four=True, stream=1),
        dict(experts=True, four=True, groups="1"),
    ):
        with pytest.raises(ValueError):
            ordered_mx.projector(**bad)
