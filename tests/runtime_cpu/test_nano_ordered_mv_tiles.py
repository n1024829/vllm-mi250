"""Offline compilation, dispatch and interpreter parity for Nano prompt projections."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("tile,width", [(2, 768), (4, 768), (4, 1536), (4, 3072), (8, 3072), (16, 3072)])
def test_compile_tiled_projection(tile, width):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from vllm_cdna2.models.mistral5_nano.ordered_device import OPTS
    from vllm_cdna2.models.mistral5_nano.ordered_mv import ordered_mv_tiled

    source = ASTSource(
        fn=ordered_mv_tiled,
        signature=dict(X="*u16", W="*u16", Y="*fp32", M="i32", T="i32"),
        constexprs=dict(K=width, BLOCK_T=tile),
    )
    compiled = triton.compile(source, target=GPUTarget("hip", "gfx90a", 64), options=OPTS)
    assert compiled.asm["hsaco"]


def test_tile_dispatch(monkeypatch):
    import torch

    from vllm_cdna2.models.mistral5_nano import ordered_mv as mv

    class Input(torch.Tensor):
        is_cuda = True

    calls = []

    class Record:
        def __init__(self, tiled):
            self.tiled = tiled

        def __getitem__(self, grid):
            def launch(x, w, out, *args, **kwargs):
                assert x.dtype == w.dtype == torch.uint16 and x.is_contiguous()
                assert out.dtype == torch.float32 and not kwargs["enable_fp_fusion"]
                calls.append((self.tiled, grid, args))
                out.zero_()

            return launch

    monkeypatch.setattr(mv, "ordered_mv", Record(False))
    monkeypatch.setattr(mv, "ordered_mv_tiled", Record(True))
    x = torch.zeros(768, 512, dtype=torch.bfloat16).T.as_subclass(Input)
    w = torch.zeros(9, 768, dtype=torch.bfloat16)
    mv.project(x, w)
    assert calls.pop() == (False, (2, 512), (9, 768))
    for rows in (1, 4, 16, 17, 504, 511, 512):
        out = mv.project(x[:rows], w, tile_tokens=4)
        assert out.shape == (rows, 9) and out.dtype == torch.bfloat16
        if rows > 16:
            assert calls.pop() == (True, (2, (rows + 3) // 4), (9, rows, 768, 4))
        else:
            assert calls.pop() == (False, (2, rows), (9, 768))
    for invalid in (True, 2.0, 3, 0, 32):
        with pytest.raises(ValueError, match="token tile"):
            mv.project(x, w, tile_tokens=invalid)


def test_tiled_projection_interpreter():
    path = Path(__file__).parents[1] / "helpers" / "nano_ordered_mv_tiles.py"
    subprocess.run(
        [sys.executable, str(path)], env={**os.environ, "TRITON_INTERPRET": "1"}, timeout=180, check=True
    )


def test_four_read_launches(monkeypatch):
    from types import SimpleNamespace

    import torch

    from vllm_cdna2.models.mistral5_nano import four_reads, ordered_mv

    class Input(torch.Tensor):
        is_cuda = True

    calls = []

    class Record:
        def __getitem__(self, grid):
            def run(x, w, out, *args, **kwargs):
                assert x.dtype == w.dtype == torch.uint16 and x.is_contiguous()
                assert out.shape == (4, len(w)) and out.dtype == torch.float32
                assert kwargs == dict(num_warps=1, num_stages=1, enable_fp_fusion=False)
                calls.append((grid, args))
                return SimpleNamespace(n_spills=spills)

            return run

    spills = 0
    monkeypatch.setattr(ordered_mv, "ordered_mv_tiled", Record())
    monkeypatch.setattr(ordered_mv, "ordered_mv", Record())
    x = torch.empty(3072, 4, dtype=torch.bfloat16).T.as_subclass(Input)
    w = torch.empty(128, 3072, dtype=torch.bfloat16)
    four_reads.launch(x, w)
    four_reads.launch(x, w[:4])
    assert calls == [((16, 1), (128, 4, 3072, 4)), ((1, 4), (4, 3072))]
    for bad in (x[:3], x.float(), x[:, :768]):
        with pytest.raises(ValueError, match="four BF16"):
            four_reads.launch(bad, w)
    spills = 1
    with pytest.raises(RuntimeError, match="spill"):
        four_reads.launch(x, w)
