"""Offline gfx90a compilation and CPU execution of the prefill kernels."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("width", [64, 2048])
def test_compile_prefill_attention(width):
    from vllm_cdna2.models.mistral5_nano.prefill_attention import _product, _unpack

    compile_kernel(
        _unpack,
        dict(
            KV="*u8",
            Blocks="*i64",
            Offsets="*i64",
            Lengths="*i32",
            Lut="*fp32",
            Keys="*fp32",
            Values="*fp32",
            stride="i32",
        ),
        N=width,
    )
    for score in (True, False):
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

    compiled = triton.compile(
        ASTSource(fn=fn, signature=signature, constexprs=constants),
        target=GPUTarget("hip", "gfx90a", 64),
        options=OPTS,
    )
    assert compiled.asm["hsaco"]
    assert ".amdhsa_private_segment_fixed_size 0" in compiled.asm["amdgcn"]


def test_prefill_interpreter():
    path = Path(__file__).parents[1] / "helpers" / "nano_prefill_4k.py"
    subprocess.run(
        [sys.executable, str(path)], env={**os.environ, "TRITON_INTERPRET": "1"}, timeout=150, check=True
    )
