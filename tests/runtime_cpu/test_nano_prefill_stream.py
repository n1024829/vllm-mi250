"""Ordered MXFP4 prefill selection and CPU Triton interpreter parity."""

import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import pytest


@pytest.mark.parametrize("repeat,k", [(10, 768), (1, 4096)])
@pytest.mark.parametrize("rows", [1, 16, 17, 511, 512])
def test_prefill_stream_dispatch(rows, repeat, k):
    import torch

    from vllm_cdna2.models.mistral5_nano import ordered_mx

    counts = Counter()
    project = ordered_mx.projector(
        experts=True, four=True, max_rows=512, expert_dispatch=counts, prefill_stream=True
    )
    n = 4096 if repeat == 10 else 768
    with torch.device("meta"):
        ids = torch.empty((rows, 10), dtype=torch.int32)
        out = torch.empty((rows * 10, n), dtype=torch.bfloat16)
        for width in (k, k - 32):
            x = torch.empty((rows * 10 // repeat, width), dtype=torch.bfloat16)
            w = torch.empty((512, n, width // 2), dtype=torch.uint8)
            scales = torch.empty((512, n, width // 32), dtype=torch.uint8)
            counts.clear()
            with (
                patch.object(torch.Tensor, "is_cuda", True),
                patch.object(ordered_mx, "_expert_four") as base,
                patch.object(ordered_mx, "_expert_stream") as wide,
            ):
                project(x, w, scales, ids, out, "packed", repeat=repeat)
                enabled = rows > 16 and width == k
                selected, other = (wide, base) if enabled else (base, wide)
                selected.__getitem__.assert_called_once_with((rows * 10, n // 16))
                other.__getitem__.assert_not_called()
                assert counts == {("prefill_stream" if enabled else "tile16"): 1}


def test_prefill_stream_layout_guards():
    from vllm_cdna2.models.mistral5_nano.ordered_mx import projector

    with pytest.raises(ValueError, match="boolean"):
        projector(experts=True, four=True, prefill_stream=1)
    with pytest.raises(ValueError, match="four-way"):
        projector(prefill_stream=True)
    for conflict in ({"tiles": (16, 0)}, {"reuse": True}, {"expert_tile": 8}):
        with pytest.raises(ValueError, match="default Petit"):
            projector(experts=True, four=True, prefill_stream=True, **conflict)


def test_prefill_stream_interpreter():
    root = Path(__file__).resolve().parents[2]
    pythonpath = os.pathsep.join(filter(None, [str(root), os.environ.get("PYTHONPATH")]))
    subprocess.run(
        [sys.executable, __file__],
        env={**os.environ, "TRITON_INTERPRET": "1", "PYTHONPATH": pythonpath},
        timeout=300,
        check=True,
    )


if __name__ == "__main__":
    import torch

    from vllm_cdna2.models.mistral5_nano.ordered_mx import projector

    torch.manual_seed(249)
    weights = torch.randint(0, 256, (512, 16, 128), dtype=torch.uint8)
    scales = torch.randint(115, 135, (512, 16, 8), dtype=torch.uint8)
    ids = (torch.arange(170, dtype=torch.int32).reshape(17, 10) * 13 + 511) % 512
    for repeat in (1, 10):
        x = torch.randn(170 // repeat, 256).bfloat16()
        baseline = torch.full((170, 16), float("nan"), dtype=torch.bfloat16)
        candidate = torch.full_like(baseline, float("nan"))
        for enabled, out in ((False, baseline), (True, candidate)):
            counts = Counter()
            run = projector(
                experts=True, four=True, max_rows=512, expert_dispatch=counts, prefill_stream=enabled
            )
            with patch.object(torch.Tensor, "is_cuda", True):
                run(x, weights, scales, ids, out, "packed", repeat=repeat)
            assert counts == {("prefill_stream" if enabled else "tile16"): 1}
            assert torch.isfinite(out).all()
        assert torch.equal(baseline.view(torch.int16), candidate.view(torch.int16))
