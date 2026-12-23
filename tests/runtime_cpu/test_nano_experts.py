"""Offline wave64 compilation and ordered MXFP4 interpreter checks."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("k,n,repeat", [(768, 4096, 10), (4096, 768, 1)])
@pytest.mark.parametrize(
    "tile,paired,tiled",
    [
        (8, False, False),
        (16, False, False),
        (32, False, False),
        (16, True, False),
        (8, True, True),
        (16, True, True),
        (32, True, True),
    ],
)
def test_compile_experts(k, n, repeat, tile, paired, tiled):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from vllm_cdna2.models.mistral5_nano.ordered_mx import _expert_four, _expert_pairs

    routes = dict(Owners="*i32", Slots="*i64") if paired else dict(Ids="*i32")
    compiled = triton.compile(
        ASTSource(
            fn=_expert_pairs if paired else _expert_four,
            signature=dict(X="*bf16", W="*u8", S="*u8", **routes, Y="*bf16"),
            constexprs=dict(K=k, N=n, REPEAT=repeat, B=tile, TILED=tiled, STORAGE=32 if tiled else 0),
        ),
        target=GPUTarget("hip", "gfx90a", 64),
        options=dict(num_warps=1, num_stages=1, enable_fp_fusion=False),
    )
    assert compiled.asm["hsaco"]
    asm = compiled.asm["amdgcn"]
    stats = dict(re.findall(r"\.(\w+_count):\s+(\d+)", asm))
    assert ".amdhsa_private_segment_fixed_size 0" in asm
    assert ".amdhsa_group_segment_fixed_size 0" in asm
    assert stats["vgpr_spill_count"] == stats["sgpr_spill_count"] == "0"


def test_projector_switches_conflict():
    from vllm_cdna2.models.mistral5_nano.ordered_mx import projector

    with pytest.raises(ValueError, match="conflicts with Petit"):
        projector(experts=True, four=True, tiles=(32, 32), expert_tile=8)
    with pytest.raises(ValueError, match="conflicts with Petit"):
        projector(experts=True, four=True, tiles=(32, 32), single=(16, 8), expert_tile=32)
    with pytest.raises(ValueError, match="four-way"):
        projector(experts=True, four=False, expert_tile=8)
    with pytest.raises(ValueError, match="four-way"):
        projector(experts=True, four=False, reuse=True)


def test_expert_interpreter():
    helper = Path(__file__).parents[1] / "helpers" / "nano_experts.py"
    subprocess.run(
        [sys.executable, str(helper)], env={**os.environ, "TRITON_INTERPRET": "1"}, check=True, timeout=180
    )
