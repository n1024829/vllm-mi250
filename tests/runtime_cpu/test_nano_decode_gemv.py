"""Compile for MI210 without a device and execute both trees in the interpreter."""

import os
import subprocess
import sys
from pathlib import Path


def test_parallel_mv_gfx90a():
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from vllm_cdna2.models.mistral5_nano.decode_gemv import parallel_mv

    source = ASTSource(fn=parallel_mv, signature=dict(X="*u16", W="*u16", Y="*fp32"))
    kernel = triton.compile(
        source,
        target=GPUTarget("hip", "gfx90a", 64),
        options=dict(num_warps=1, num_stages=1, enable_fp_fusion=False),
    )
    assert kernel.asm["hsaco"]
    assert ".amdhsa_private_segment_fixed_size 0" in kernel.asm["amdgcn"]


def test_gemv_interpreter():
    helper = Path(__file__).parents[1] / "helpers" / "nano_decode_gemv.py"
    subprocess.run(
        [sys.executable, str(helper)], env={**os.environ, "TRITON_INTERPRET": "1"}, check=True, timeout=120
    )
