"""Offline gfx90a compilation and interpreter checks for the M2.62 kernel."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("bm", [1, 2, 4])
def test_compile_vocab_head_kernel(bm):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from vllm_cdna2.models.mistral5_nano import vocab_head_kernel as kernel

    signature = dict(W="*bf16", X="*fp32", Y="*fp32", V="i32", K="i32", M="i32")
    parameters = dict(BN=8, BK=8, BM=bm)
    for attrs in ({}, {(i,): [["tt.divisibility", 16]] for i in range(3)}):
        compiled = triton.compile(
            ASTSource(fn=kernel._project, signature=signature, constexprs=parameters, attrs=attrs),
            target=GPUTarget("hip", "gfx90a", 64),
            options=kernel.OPTIONS,
        )
        assert compiled.asm["hsaco"]
        fields = dict(re.findall(r"^\s+(?:-\s+)?\.(\w+):\s+(\d+)$", compiled.asm["amdgcn"], re.MULTILINE))
        assert fields["wavefront_size"] == "64"
        assert fields["private_segment_fixed_size"] == "0"
        assert fields["group_segment_fixed_size"] == "0"
        assert fields["sgpr_spill_count"] == fields["vgpr_spill_count"] == "0"


def test_vocab_head_interpreter():
    path = Path(__file__).parents[1] / "helpers" / "nano_vocab_head.py"
    root = Path(__file__).resolve().parents[2]
    pythonpath = os.pathsep.join(filter(None, [str(root), os.environ.get("PYTHONPATH")]))
    subprocess.run(
        [sys.executable, str(path)],
        env={**os.environ, "TRITON_INTERPRET": "1", "PYTHONPATH": pythonpath},
        timeout=180,
        check=True,
    )


def test_selector_and_off_path_do_not_import_torch_or_kernel():
    code = (
        "import sys\n"
        "from vllm_cdna2.models.mistral5_nano import vocab_head\n"
        "assert vocab_head.options() == 'off'\n"
        "assert vocab_head.prepare(object(), 'off') is None\n"
        "assert not {'torch', 'triton', 'vllm',\n"
        "    'vllm_cdna2.models.mistral5_nano.vocab_head_kernel'}.intersection(sys.modules)\n"
    )
    env = {**os.environ}
    env.pop("VLLM_CDNA2_NANO_VOCAB_HEAD", None)
    root = Path(__file__).resolve().parents[2]
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(root), env.get("PYTHONPATH")]))
    subprocess.run([sys.executable, "-c", code], env=env, timeout=60, check=True)
