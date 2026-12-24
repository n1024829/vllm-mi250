"""Compile actual TP1 shapes without a GPU and exercise the interpreter on CPU."""

import os
import re
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest


@pytest.mark.parametrize("n,k,repeat", [(4096, 768, 10), (768, 4096, 1)])
@pytest.mark.parametrize("width,storage", [(0, 0), (8, 0), (16, 0), (32, 0), (8, 32), (16, 32)])
def test_compile_petit(n, k, repeat, width, storage):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from vllm_cdna2.models.mistral5_nano.ordered_mx import _expert_four

    signature = dict(X="*bf16", W="*u8", S="*u8", Ids="*i32", Y="*bf16")
    aligned = {(i,): [["tt.divisibility", 16]] for i in range(len(signature))}
    for attrs in ({}, aligned):
        compiled = triton.compile(
            ASTSource(
                fn=_expert_four,
                signature=signature,
                attrs=attrs,
                constexprs=dict(K=k, N=n, REPEAT=repeat, B=width or 16, TILED=bool(width), STORAGE=storage),
            ),
            target=GPUTarget("hip", "gfx90a", 64),
            options=dict(num_warps=1, num_stages=1, enable_fp_fusion=False),
        )
        assert compiled.asm["hsaco"]
        asm = compiled.asm["amdgcn"]
        stats = dict(re.findall(r"\.(\w+_count):\s+(\d+)", asm))
        print(n, k, width, "aligned" if attrs else "generic", stats)
        assert ".amdhsa_private_segment_fixed_size 0" in asm
        assert ".amdhsa_group_segment_fixed_size 0" in asm
        assert stats["vgpr_spill_count"] == stats["sgpr_spill_count"] == "0"


@pytest.mark.parametrize("rows", [1, 17, 504, 512])
def test_petit_grid_and_layout_guards(rows):
    import torch

    from vllm_cdna2.models.mistral5_nano import ordered_mx

    run = ordered_mx.projector(experts=True, four=True, max_rows=512, tiles=(8, 32))
    with (
        torch.device("meta"),
        patch.object(torch.Tensor, "is_cuda", True),
        patch.object(ordered_mx, "_expert_four") as kernel,
    ):
        ids = torch.empty((rows, 10), dtype=torch.int32)
        for n, k, repeat, b in [(4096, 768, 10, 8), (768, 4096, 1, 32)]:
            x = torch.empty((rows * 10 // repeat, k), dtype=torch.bfloat16)
            out = torch.empty((rows * 10, n), dtype=torch.bfloat16)
            scales = torch.empty((512, n // b, k // 32, b), dtype=torch.uint8)
            w = torch.empty((*scales.shape, 16), dtype=torch.uint8)
            run(x, w, scales, ids, out, "packed", repeat=repeat)
            kernel.__getitem__.assert_called_with((rows * 10, n // b))
            assert kernel.__getitem__.return_value.call_args.args[5:] == (k, n, repeat, b, True)
            for bad_w, bad_s in [
                (w.view(512, n, k // 2), scales),
                (w, scales.view(512, n, k // 32)),
                (w, scales.float()),
                (w.view(512, n // 16, k // 32, 16, 16), scales.view(512, n // 16, k // 32, 16)),
            ]:
                with pytest.raises(ValueError, match="Invalid ordered"):
                    run(x, bad_w, bad_s, ids, out, "packed", repeat=repeat)
        assert kernel.__getitem__.call_count == 2


def test_petit_interpreter():
    helper = Path(__file__).parents[1] / "helpers" / "nano_petit.py"
    subprocess.run(
        [sys.executable, str(helper)], env={**os.environ, "TRITON_INTERPRET": "1"}, check=True, timeout=240
    )


def test_one_bank_across_row_transitions():
    from collections import Counter

    import torch

    from vllm_cdna2.models.mistral5_nano import ordered_mx

    counts = Counter()
    run = ordered_mx.projector(
        experts=True, four=True, max_rows=512, tiles=(32, 32), single=(16, 8), dispatch=counts
    )
    with (
        torch.device("meta"),
        patch.object(torch.Tensor, "is_cuda", True),
        patch.object(ordered_mx, "_expert_four") as kernel,
    ):
        for n, k, repeat, b in [(4096, 768, 10, 16), (768, 4096, 1, 8)]:
            s = torch.empty((512, n // 32, k // 32, 32), dtype=torch.uint8)
            w = torch.empty((*s.shape, 16), dtype=torch.uint8)
            for rows in (1, 2, 17, 512, 1):
                ids = torch.empty((rows, 10), dtype=torch.int32)
                x = torch.empty((rows * 10 // repeat, k), dtype=torch.bfloat16)
                out = torch.empty((rows * 10, n), dtype=torch.bfloat16)
                run(x, w, s, ids, out, "packed", repeat=repeat)
                width = b if rows == 1 else 32
                kernel.__getitem__.assert_called_with((rows * 10, n // width))
                call = kernel.__getitem__.return_value.call_args
                assert call.args[1] is w and call.args[2] is s
                assert call.args[8] == width and call.kwargs["STORAGE"] == (32 if rows == 1 else 0)
    assert counts == {("w1", 16): 2, ("w2", 8): 2, ("w1", 32): 3, ("w2", 32): 3}
