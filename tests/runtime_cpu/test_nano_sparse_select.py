"""Compile the production tile shapes and run synthetic scores without a device."""

import pytest


@pytest.mark.parametrize("previous,final", [(False, True), (False, False), (True, True), (True, False)])
def test_compile_sparse_topk(previous, final):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from vllm_cdna2.models.mistral5_nano.ops import sparse_topk

    signature = dict(
        Scores="*fp32", Ends="*i32", Output="*i32" if final else "*i64", start="i32", width="i32"
    )
    constants = dict(FINAL=final)
    if previous:
        signature["Previous"] = "*i64"
    else:
        constants["Previous"] = None
    compiled = triton.compile(
        ASTSource(fn=sparse_topk, signature=signature, constexprs=constants),
        target=GPUTarget("hip", "gfx90a", 64),
        options={"num_warps": 8},
    )
    assert compiled.asm["hsaco"]
    assert compiled.metadata.shared <= 64 * 1024


def test_sparse_topk_interpreter():
    import os
    import subprocess
    import sys
    from pathlib import Path

    path = Path(__file__).parents[1] / "helpers" / "nano_sparse_select.py"
    subprocess.run(
        [sys.executable, str(path)], env={**os.environ, "TRITON_INTERPRET": "1"}, timeout=120, check=True
    )
