"""Compile the single-token specialization offline and interpret on the CPU."""

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch


def test_multiply_diagnostic_keeps_ordered_steps():
    import torch

    from vllm_cdna2.models.mistral5_nano import ordered_device, prefill

    state = torch.zeros(24, 64, 128)
    q = torch.zeros(24, 128, dtype=torch.bfloat16)
    launch = MagicMock()
    with (
        patch.object(torch.Tensor, "is_cuda", True),
        patch.object(ordered_device, "normalize", side_effect=lambda x: x.float()),
        patch.object(ordered_device, "_step", launch),
        patch.object(prefill, "_chunk") as chunk,
    ):
        ordered_device.recurrent(
            state,
            q,
            q.new_zeros(24, 3, 128),
            q.new_zeros(24, 3, 64),
            torch.ones(24, 3),
            torch.ones(24),
            divide=False,
            wave64=True,
        )
    chunk.__getitem__.assert_not_called()
    calls = launch.__getitem__.return_value.call_args_list
    assert [c.args[5] for c in calls] == [0, 1, 2, 3]
    assert calls[-1].args[6] is False


def test_wave64_compile_decode():
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from vllm_cdna2.models.mistral5_nano.ordered_device import OPTS
    from vllm_cdna2.models.mistral5_nano.prefill import _chunk

    signature = dict(
        M="*fp32", Q="*fp32", K="*fp32", V="*bf16", Beta="*fp32", Decay="*fp32", Y="*bf16", Final="*fp32"
    )
    aligned = {(i,): [["tt.divisibility", 16]] for i in range(len(signature))}
    # HIP specialises small allocations for buffer operations. With this attribute
    # the old wide index compiled to the same 60 scalar spills as the control.
    small = {i: attrs + [["tt.pointer_range", 32]] for i, attrs in aligned.items()}
    for attrs in ({}, aligned, small):
        compiled = triton.compile(
            ASTSource(fn=_chunk, signature=signature, constexprs={"T": 1, "RELOAD": True}, attrs=attrs),
            target=GPUTarget("hip", "gfx90a", 64),
            options=OPTS,
        )
        assert compiled.asm["hsaco"]
        fields = dict(
            line.strip().split(": ", 1)
            for line in compiled.asm["amdgcn"].splitlines()
            if "_spill_count: " in line
        )
        assert int(fields[".sgpr_spill_count"]) == int(fields[".vgpr_spill_count"]) == 0
        assert "v_readlane_b32" not in compiled.asm["amdgcn"]
        assert "v_writelane_b32" not in compiled.asm["amdgcn"]
        assert ".amdhsa_private_segment_fixed_size 0" in compiled.asm["amdgcn"]


def test_wave64_interpreter():
    helper = Path(__file__).parents[1] / "helpers" / "nano_wave64.py"
    subprocess.run(
        [sys.executable, str(helper)], env={**os.environ, "TRITON_INTERPRET": "1"}, timeout=240, check=True
    )
