"""Numerical and launch checks for two-token ordered prefill panels."""

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch


def test_panel_tile_interpreter():
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve())],
        env={**os.environ, "TRITON_INTERPRET": "1"},
        check=True,
        timeout=120,
    )


def interpret():
    import torch

    from vllm_cdna2.models.mistral5_nano import ordered_panel as panel

    assert os.environ["TRITON_INTERPRET"] == "1"
    torch.manual_seed(67)
    for count, k, mode in ((17, 768, "bf16"), (18, 64, "trunc_signed"), (17, 384, "lookup")):
        x = torch.randn(count, k).bfloat16()
        w = torch.randint(0, 120, (16, k), dtype=torch.uint8)
        if mode == "bf16":
            w = torch.randn(16, k).bfloat16()
        scales = torch.randint(124, 129, (16, k // 32), dtype=torch.uint8)
        expected = torch.empty(count, 16)
        actual = torch.full((count + 1, 16), float("nan"))
        panel.project(x, w, scales, None, expected, mode)
        panel.project(x, w, scales, None, actual[:-1], mode, prefill_tile=True)
        assert expected.isfinite().all() and expected.any()
        assert torch.equal(actual[:-1].view(torch.int32), expected.view(torch.int32))
        assert actual[-1].isnan().all()

    with patch.object(panel, "_panels") as base, patch.object(panel, "_panels_tiled") as tiled:
        for count, mode, repeat in ((1, "bf16", 1), (16, "lookup", 1), (17, "packed", 1), (20, "packed", 10)):
            panel.project(x, w, scales, None, torch.empty(count, 16), mode, repeat, prefill_tile=True)
        assert base.__getitem__.call_count == 4
        tiled.__getitem__.assert_not_called()
        for count in (17, 512):
            panel.project(x, w, scales, None, torch.empty(count, 16), "lookup", prefill_tile=True)
            tiled.__getitem__.assert_called_with(((count + 1) // 2, 1))


if __name__ == "__main__":
    interpret()


def test_panel_tile_compile():
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from vllm_cdna2.models.mistral5_nano import ordered_panel
    from vllm_cdna2.models.mistral5_nano.ordered_device import OPTS

    for mode in ("trunc_signed", "lookup"):
        source = ASTSource(
            fn=ordered_panel._panels_tiled,
            signature=dict(X="*bf16", W="*u8", S="*u8", Y="*bf16", TOKENS="i32"),
            constexprs=dict(K=3072, N=1536, MODE=mode, B=16, PREFIX=2560, TAIL=256),
        )
        compiled = triton.compile(source, target=GPUTarget("hip", "gfx90a", 64), options=OPTS)
        assert compiled.asm["hsaco"]


def test_ordered_projector_forwards_only_opted_in_panel_tiles():
    import torch

    from vllm_cdna2.models.mistral5_nano import ordered_mx, ordered_panel

    with torch.device("meta"):
        x = torch.empty(17, 768, dtype=torch.bfloat16)
        raw = torch.empty(16, 768, dtype=torch.uint8)
        scales = torch.empty(16, 24, dtype=torch.uint8)
        ids = torch.empty(1, dtype=torch.int32)
        out = torch.empty(17, 16, dtype=torch.bfloat16)
    for enabled in (False, True):
        run = ordered_mx.projector(panels=True, max_rows=512, prefill_panel=enabled)
        with patch.object(torch.Tensor, "is_cuda", True), patch.object(ordered_panel, "project") as panel:
            run(x, raw, scales, ids, out, "lookup")
        assert panel.call_args.kwargs == ({"prefill_tile": True} if enabled else {})
