"""Short rows and unaligned inputs must respect the original eight-lane tree."""

import pytest


@pytest.mark.parametrize("offset", [0, 1])
def test_ordered_key_bits(offset):
    import torch
    import triton

    from scripts.nano_prefill_loads import PLANS, launch
    from vllm_cdna2.models.mistral5_nano.ordered_mv import ordered_mv

    generator = torch.Generator(device="cuda").manual_seed(156)

    def draw(n):
        values = torch.randn(n * 3072 + offset, device="cuda", generator=generator)
        return values.bfloat16()[offset:].view(n, 3072)

    x, w = draw(17), draw(129)
    ref = torch.empty((len(x), len(w)), dtype=torch.float32, device="cuda")
    ordered_mv[(triton.cdiv(len(w), 8), len(x))](
        x.view(torch.uint16),
        w.view(torch.uint16),
        ref,
        len(w),
        3072,
        num_warps=1,
        num_stages=1,
        enable_fp_fusion=False,
    )
    for plan in PLANS:
        y, _ = launch(x, w, plan)
        assert torch.equal(y.view(torch.int32), ref.view(torch.int32)), plan
        assert torch.equal(y.bfloat16().view(torch.int16), ref.bfloat16().view(torch.int16)), plan
