"""Layout C must match each independent launch before and after the BF16 cast."""

import pytest


@pytest.mark.parametrize("offset", [0, 1])
def test_four_slot_projections(offset):
    import torch

    from vllm_cdna2.models.mistral5_nano.four_reads import launch, matrices
    from vllm_cdna2.models.mistral5_nano.ordered_mv import ordered_mv

    rng = torch.Generator(device="cuda").manual_seed(514 + offset)

    def draw(n, k):
        flat = torch.randn(n * k + offset, device="cuda", generator=rng)
        return flat.bfloat16()[offset:].view(n, k)

    for n, k in sorted(set(matrices().values())):
        x = draw(4, k)
        w = draw(n, k)
        x[:, :32] = x.new_tensor([1, -2, 4, -8])[:, None]
        w[:4].zero_()
        terms = w.new_tensor([2**24, 1, -(2**24), 1])
        w[0, :32:8] = terms
        w[1, :4] = terms
        w[2:4, 0] = 1
        w[2:4, 8] = w.new_tensor([1 / 256, 3 / 256])
        ref = torch.empty(4, n, device="cuda")
        for row, out in zip(x.split(1), ref.split(1), strict=True):
            ordered_mv[((n + 7) // 8, 1)](
                row.view(torch.uint16),
                w.view(torch.uint16),
                out,
                n,
                k,
                num_warps=1,
                num_stages=1,
                enable_fp_fusion=False,
            )
        assert ref[0, :4].tolist() == [1, 1, 1 + 1 / 256, 1 + 3 / 256]
        assert ref[0, 2:4].bfloat16().float().tolist() == [1, 1 + 1 / 64]
        actual = launch(x, w)
        assert torch.equal(actual.view(torch.int32), ref.view(torch.int32))
        assert torch.equal(actual.bfloat16().view(torch.int16), ref.bfloat16().view(torch.int16))
