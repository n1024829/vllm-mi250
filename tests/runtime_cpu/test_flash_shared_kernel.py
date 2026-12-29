import pytest
import torch

from vllm_cdna2.models.mistral5_flash.shared_graph import DIM, WIDTH, project


@pytest.mark.parametrize("shape", [(DIM, WIDTH), (WIDTH, DIM)])
def test_shared_operands(shape, monkeypatch):
    from vllm_cdna2.models.mistral5 import mistral5_launch as launch

    n, k = shape
    x = torch.empty((1, k), dtype=torch.bfloat16)
    w = torch.empty((n, k), dtype=torch.bfloat16)
    out = torch.empty((1, n), dtype=torch.float32)
    calls = []

    class Kernel:
        def __getitem__(self, grid):
            def run(x, w, s, ids, y, **kwargs):
                calls.append((grid, kwargs["K"], kwargs["MODE"], kwargs["FP32_PARTIAL"], y.dtype))

            return run

    monkeypatch.setattr(launch.ops, "gemv", Kernel())
    project(x, w, out)
    assert calls == [((1, n // 8), k, "bf16", True, torch.float32)]
    for args in ((x.float(), w, out), (x, w.T, out), (x, w, out.bfloat16()), (x, w[:, :-1], out)):
        with pytest.raises(ValueError):
            project(*args)
