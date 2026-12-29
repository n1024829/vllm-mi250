"""Cover misaligned operands, alternating signs and the masked token tail."""

import pytest


@pytest.mark.parametrize("n,k", [(4096, 3072), (3072, 4096), (12288, 3072), (3072, 12288)])
def test_ordered_cold_panels(n, k):
    import torch

    from scripts.nano_cold_panels import PLANS, launch
    from vllm_cdna2.models.mistral5_nano.ordered_panel import project

    rng = torch.Generator(device="cuda").manual_seed(169)
    t = 385

    def bytes_(rows, width, lo, hi):
        data = torch.randint(lo, hi, (rows * width + 1,), device="cuda", dtype=torch.uint8, generator=rng)
        return data[1:].view(rows, width)

    x = torch.randn(t * k + 1, device="cuda", generator=rng).bfloat16()[1:].view(t, k)
    w = bytes_(n, k, 0, 127) | (bytes_(n, k, 0, 2) << 7)
    raw = torch.empty(n * k + 1, device="cuda", dtype=torch.uint8)
    raw[1:].copy_(w.flatten())
    w = raw[1:].view(n, k)
    codes = bytes_(n, k // 32, 121, 131)
    for dtype, word in ((torch.float32, torch.int32), (torch.bfloat16, torch.int16)):
        expected = x.new_empty((t, n), dtype=dtype)
        project(x, w, codes, codes, expected, "trunc_signed")
        assert torch.isfinite(expected).all()
        for plan in PLANS:
            guard = torch.full((t + 2, n), -1, device=x.device, dtype=word)
            launch(x, w, codes, guard[1:-1].view(dtype), plan)
            assert torch.equal(guard[1:-1], expected.view(word)), (n, k, dtype, plan)
            assert (guard[0] == -1).all() and (guard[-1] == -1).all()
        with pytest.raises(ValueError):
            launch(x[:383], w, codes, expected[:383], PLANS[0])
        with pytest.raises(ValueError):
            launch(x, w, codes[:, 1:], expected, PLANS[0])
