"""Cover misaligned operands, alternating signs and the masked token tail."""

import pytest


@pytest.mark.parametrize("n,k", [(4096, 3072), (3072, 4096), (12288, 3072), (3072, 12288)])
@pytest.mark.parametrize("t", [384, 385, 504, 512])
def test_ordered_cold_panels(n, k, t):
    import torch

    from scripts.nano_cold_panels import PLANS, launch
    from vllm_cdna2.models.mistral5_nano import signed_panels
    from vllm_cdna2.models.mistral5_nano.ordered_panel import project

    rng = torch.Generator(device="cuda").manual_seed(169)

    def bytes_(rows, width, lo, hi):
        data = torch.randint(lo, hi, (rows * width + 1,), device="cuda", dtype=torch.uint8, generator=rng)
        return data[1:].view(rows, width)

    x = torch.randn(t * k + 1, device="cuda", generator=rng).bfloat16()[1:].view(t, k)
    w = bytes_(n, k, 0, 127) | (bytes_(n, k, 0, 2) << 7)
    raw = torch.empty(n * k + 1, device="cuda", dtype=torch.uint8)
    raw[1:].copy_(w.flatten())
    w = raw[1:].view(n, k)
    codes = bytes_(n, k // 32, 121, 131)
    installed = signed_panels._projector((n, k), (w.data_ptr(), codes.data_ptr()))
    original = (x.clone(), w.clone(), codes.clone())
    for dtype, word in ((torch.float32, torch.int32), (torch.bfloat16, torch.int16)):
        expected = x.new_empty((t, n), dtype=dtype)
        project(x, w, codes, codes, expected, "trunc_signed")
        assert torch.isfinite(expected).all()
        for plan in (*PLANS, None) if t == 385 else (None,):
            guard = torch.full((t + 2, n), -1, device=x.device, dtype=word)
            out = guard[1:-1].view(dtype)
            if plan is None:
                installed(x, w, codes, codes, out, "trunc_signed")
            else:
                launch(x, w, codes, out, plan)
            assert torch.equal(guard[1:-1], expected.view(word)), (n, k, dtype, plan)
            assert (guard[0] == -1).all() and (guard[-1] == -1).all()
        with pytest.raises(ValueError):
            launch(x[:383], w, codes, expected[:383], PLANS[0])
        with pytest.raises(ValueError):
            launch(x, w, codes[:, 1:], expected, PLANS[0])
    assert all(torch.equal(a, b) for a, b in zip(original, (x, w, codes), strict=True))
