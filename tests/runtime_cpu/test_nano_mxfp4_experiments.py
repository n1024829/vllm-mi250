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
        ({"VLLM_CDNA2_NANO_MXFP4_STREAM": "1", "VLLM_CDNA2_NANO_PETIT_W1": "8"}, "Petit"),
        ({"VLLM_CDNA2_NANO_MXFP4_STREAM": "1", "VLLM_CDNA2_NANO_SINGLE": "32/8"}, "Petit"),
        ({"VLLM_CDNA2_NANO_MXFP4_STREAM": "1", "VLLM_CDNA2_NANO_EXPERT_TILE": "8"}, "expert layout"),
        ({"VLLM_CDNA2_NANO_MXFP4_STREAM": "1", "VLLM_CDNA2_NANO_MXFP4_FP16": "1"}, "FP16"),
        (
            {
                "VLLM_CDNA2_NANO_MXFP4_STREAM": "1",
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


@pytest.mark.parametrize("k,n,repeat", [(768, 4096, 10), (4096, 768, 1)])
def test_compile_mxfp4_stream(k, n, repeat):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from vllm_cdna2.models.mistral5_nano import ordered_mx

    signature = dict(X="*bf16", W="*u8", S="*u8", Ids="*i32", Y="*bf16")
    constants = dict(K=k, N=n, REPEAT=repeat, B=16)
    aligned = {(i,): [["tt.divisibility", 16]] for i in range(len(signature))}
    for attrs in ({}, aligned):
        compiled = triton.compile(
            ASTSource(fn=ordered_mx._expert_stream, signature=signature, constexprs=constants, attrs=attrs),
            target=GPUTarget("hip", "gfx90a", 64),
            options=dict(num_warps=1, num_stages=1, enable_fp_fusion=False),
        )
        assert compiled.asm["hsaco"]
        asm = compiled.asm["amdgcn"]
        fields = dict(re.findall(r"^\s+(?:-\s+)?\.(\w+):\s+(\d+)$", asm, re.MULTILINE))
        print("stream", k, n, repeat, "aligned" if attrs else "generic", fields)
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


def test_grouped_prefill_diagnostic_call_path(monkeypatch):
    import torch

    from scripts import nano_mxfp4_qualify as qualify
    from vllm_cdna2.models.mistral5 import mistral5_launch

    for name in (
        qualify.STREAM,
        "VLLM_CDNA2_NANO_MXFP4_FP16",
        "VLLM_CDNA2_NANO_MXFP4_INT8",
        "VLLM_CDNA2_NANO_CONV_SILU",
        "VLLM_CDNA2_NANO_GATED_RMS",
        "VLLM_CDNA2_NANO_4K",
        "VLLM_CDNA2_NANO_GRAPH_4K",
    ):
        monkeypatch.delenv(name, raising=False)

    table = torch.zeros(1, dtype=torch.bfloat16)
    bank = (
        (torch.zeros((1, 8, 8), dtype=torch.uint8), torch.zeros((1, 8, 1), dtype=torch.uint8)),
        (torch.zeros((1, 16, 8), dtype=torch.uint8), torch.zeros((1, 16, 4), dtype=torch.uint8)),
        table,
    )
    real_configure = qualify.configure
    targets = []

    def configure_spy(torch, stream):
        target = real_configure(torch, stream)
        targets.append(target)
        return target

    calls = []

    def fake_expert_block(
        x,
        ids,
        gains,
        up,
        down,
        table,
        scratch,
        out,
        *,
        routing=None,
        projector=None,
    ):
        calls.append((routing, projector))
        fill = 1.0 if projector is None else 0.0
        if projector is not None:
            targets[-1].expert_dispatch["tile16"] += 2
        for tensor in (*scratch, out):
            tensor.fill_(fill)

    monkeypatch.setattr(qualify, "configure", configure_spy)
    monkeypatch.setattr(mistral5_launch, "expert_block", fake_expert_block)
    records = qualify.grouped_prefill_diagnostic(torch, bank)
    assert len(records) == len(qualify.PREFILL_ROWS)
    assert len(calls) == 2 * len(qualify.PREFILL_ROWS)
    assert len(targets) == len(qualify.PREFILL_ROWS)
    assert all(ordered[0] is None and ordered[1] is not None for ordered in calls[::2])
    assert all(common[0] is not None and common[1] is None for common in calls[1::2])
    assert [record["rows"] for record in records] == list(qualify.PREFILL_ROWS)
    for record in records:
        assert record["rows"] in qualify.PREFILL_ROWS
        assert record["bm"] == (32 if record["rows"] >= 256 else 16)
        assert record["path"] == "prefill"
        assert record["dispatch"] == {"tile16": 2}
        assert record["routing_bytes"] > 0
        assert record["common_scratch_bytes"] > 0 and record["ordered_scratch_bytes"] > 0
        for field in ("w1", "w2", "combined"):
            stats = record[field]
            assert stats["total_words"] > 0
            assert stats["mismatch_words"] == stats["total_words"]
            assert stats["first_mismatch_index"] == 0
            assert stats["max_abs_error"] == 1.0
            assert stats["nonfinite_mismatch"] == 0
        assert record["production_candidate"] is False
        assert record["wrapper_removed"] is True
        assert record["ordered_preserved"] is True
    diagnostic = {
        "rows": [record["rows"] for record in records],
        "records": records,
        "production_candidate": False,
        "wrapper_removed": True,
        "ordered_preserved": True,
        "decision": "rejected-for-production",
        "peak_bytes": 1,
    }
    qualify.validate_prefill(diagnostic)
    diagnostic["production_candidate"] = True
    with pytest.raises(ValueError, match="rejected"):
        qualify.validate_prefill(diagnostic)


def test_projector_stream_dispatch_and_guards():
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
    multi = ordered_mx.projector(experts=True, four=True, max_rows=512, expert_dispatch=counts, stream=True)
    rows = 2
    mx = torch.empty((rows, 768), dtype=torch.bfloat16, device=meta)
    mids = torch.empty((rows, 10), dtype=torch.int32, device=meta)
    mout = torch.empty((rows * 10, 32), dtype=torch.bfloat16, device=meta)
    with patch.object(torch.Tensor, "is_cuda", True), patch.object(ordered_mx, "_expert_four") as kernel:
        multi(mx, w, s, mids, mout, "packed", repeat=10)
        kernel.__getitem__.assert_called_once_with((rows * 10, 2))
    assert counts == {"tile16": 1}

    for bad in (
        dict(experts=True, four=True, stream=True, tiles=(32, 32)),
        dict(experts=True, four=True, stream=True, single=(32, 8)),
        dict(experts=True, four=True, stream=True, reuse=True),
        dict(experts=True, four=True, stream=True, expert_tile=8),
        dict(experts=True, four=False, stream=True),
        dict(experts=True, four=True, stream=1),
        dict(experts=True, four=True, stream="1"),
    ):
        with pytest.raises(ValueError):
            ordered_mx.projector(**bad)


def test_installed_stream_only_inside_short_expert_blocks():
    import torch

    from vllm_cdna2.models.mistral5 import mistral5_launch as launch
    from vllm_cdna2.models.mistral5_nano import ordered_mx
    from vllm_cdna2.models.mistral5_nano.short_graph import ShortGraph
    from vllm_cdna2.models.mistral5_nano.weights import Bank

    short = ShortGraph(parallel=True, residual=True, stream=True)
    bank = Bank("meta", 0, 1, False)
    baseline = Counter()
    bank.ordered = SimpleNamespace(
        short_graph=short,
        expert_routes=lambda ids: None,
        project=ordered_mx.projector(experts=True, four=True, expert_dispatch=baseline),
    )
    for prefix in short.experts:
        for name, n, k in (("w1", 4096, 768), ("w2", 768, 4096)):
            key = prefix + "experts." + name + ".weight"
            bank.values[key] = torch.empty(512, n, k // 2, dtype=torch.uint8, device="meta")
            bank.values[key + "_scale"] = torch.empty(512, n, k // 32, dtype=torch.uint8, device="meta")
    x = torch.empty(1, 768, dtype=torch.bfloat16, device="meta")
    ids = torch.empty(1, 10, dtype=torch.int32, device="meta")
    gains = torch.empty(1, 10, device="meta")

    def forward():
        short.calls, short.softmax_calls, short.panel_calls = 32, 8, 80
        short.residual_counts = (72, 101, 72)
        for prefix in short.experts:
            assert bank.partial(x, ids, gains, prefix).shape == x.shape

    with (
        patch.object(torch.Tensor, "is_cuda", True),
        patch.object(launch, "prepare"),
        patch.object(launch.ops, "combine"),
        patch.object(ordered_mx, "_expert_stream") as stream,
        patch.object(ordered_mx, "_expert_four") as stock,
    ):
        bank.partial(x, ids, gains, short.experts[0])
        for capture in (False, True):
            short.forward(forward, capture=capture)
            assert short.stream_dispatch == {"stream": 56}
        bank.partial(x, ids, gains, short.experts[0])
        assert baseline == {"tile16": 4} and stock.__getitem__.call_count == 4
        calls = stream.__getitem__.return_value.call_args_list
        assert [c.args[5:9] for c in calls] == [(768, 4096, 10, 16), (4096, 768, 1, 16)] * 56
