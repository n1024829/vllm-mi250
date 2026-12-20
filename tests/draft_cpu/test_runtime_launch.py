"""Exercise the real launch wrapper on CPU with recorded Triton calls."""

import importlib.util
import sys
from types import SimpleNamespace as NS

import pytest
import torch

from vllm_cdna2.catalog import DATA


@pytest.mark.parametrize(
    "profile,nv,rows,experts,warps,bk,waves",
    [
        ("default", True, 8, 128, 2, 128, 3),
        ("default", False, 8, 128, 2, 64, 3),
        ("default", True, 16, 128, 2, 128, None),
        ("untuned", True, 8, 128, 4, 64, None),
        ("default", True, 8, 48, 4, 64, None),
    ],
)
def test_grouped_launch(monkeypatch, profile, nv, rows, experts, warps, bk, waves):
    monkeypatch.setenv("VLLM_CDNA2_PROFILE", profile)
    monkeypatch.delenv("VLLM_CDNA2_FUSION", raising=False)
    triton = NS(jit=lambda fn: fn, next_power_of_2=lambda x: 1 << (x - 1).bit_length())
    monkeypatch.setitem(sys.modules, "vllm.triton_utils", NS(triton=triton, tl=NS(constexpr=int)))
    path = DATA.parent / "models/inkling2/backend/ops/cdna2.py"
    spec = importlib.util.spec_from_file_location("launch_test", path)
    op = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(op)
    captures = []

    class Recorder:
        def __getitem__(self, grid):
            return lambda *args, **kwargs: captures.append((grid, args, kwargs))

    op._quantize_rows = op._grouped_mm = Recorder()
    x = torch.empty((rows, 1152), dtype=torch.bfloat16)
    bank = NS(shape=(experts, 2304), view=lambda dtype: None)
    routing = (None, torch.empty(rows), None)
    op.project(x, bank, bank, 1 if nv else None, 1 if nv else None, routing, rows, 1)
    assert len(captures) == 2
    grid, args, kw = captures[-1]
    assert grid == (rows, 72)
    assert args[-2:] == (32, bk)
    assert kw["num_warps"] == warps and kw["LOADER"] == (2 if warps == 2 else 0)
    assert kw.get("waves_per_eu") == waves
    assert kw["enable_fp_fusion"] is False
