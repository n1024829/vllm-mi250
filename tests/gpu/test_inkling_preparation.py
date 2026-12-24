"""Bitwise equivalence of normal and fused activation preparation on an allocated gfx90a die."""

import pytest


@pytest.mark.parametrize("nv", [True, False])
@pytest.mark.parametrize("small", [True, False])
def test_fused_preparation(gfx90a, nv, small):
    from vllm_cdna2.kernels.common.inkling import _quantize_rows, activation_table
    from vllm_cdna2.models.inkling2_mini.fusion_ops import activate, prepare
    from vllm_cdna2.models.inkling2_small.small_fusion import _small_prepare

    torch, _ = gfx90a
    seed = torch.Generator().manual_seed(208)
    rows, k, block = (16, 2304, 4096) if small else (16, 1152, 2048)
    pairs = torch.randn(rows, 2 * k, generator=seed).bfloat16().cuda()
    gamma = torch.randn(rows, generator=seed).cuda()
    table = activation_table(pairs.device)
    g, u = pairs[:, ::2].float(), pairs[:, 1::2].float()
    activated = (
        (((4 * (g / 4).tanh() * g.sigmoid()) * (25 * (u / 25).tanh())) * gamma[:, None])
        .bfloat16()
        .contiguous()
    )
    expected = torch.empty_like(activated, dtype=torch.float16 if nv else torch.bfloat16)
    peaks = gamma.new_zeros(rows)
    _quantize_rows[(rows,)](activated, expected, peaks, k, block, nv, enable_fp_fusion=False)
    if small:
        actual = torch.zeros_like(expected)
        maxima = torch.zeros_like(peaks)
        ids = torch.arange(rows, device=pairs.device) + 48
        ids[1] = 47
        padding = torch.tensor([False, True], device=pairs.device)
        _small_prepare[(rows,)](
            pairs.view(torch.int32),
            gamma,
            table,
            ids,
            padding,
            48,
            actual,
            maxima,
            k,
            block,
            nv,
            num_warps=8 if nv else 4,
            num_stages=1,
            enable_fp_fusion=False,
        )
        for tensor in expected, peaks:
            tensor[1].zero_()
            tensor[8:].zero_()
    else:
        assert torch.equal(activate(pairs, gamma, table).view(torch.int16), activated.view(torch.int16))
        actual, maxima = prepare(pairs, gamma, table, nv)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    if nv:
        assert torch.equal(maxima.view(torch.int32), peaks.view(torch.int32))


def test_mini_reduction(gfx90a):
    from vllm_cdna2.models.inkling2_mini.fusion_ops import combine

    torch, _ = gfx90a
    down = torch.randn(16, 2304, generator=torch.Generator().manual_seed(217)).bfloat16().cuda()
    expected = down.view(2, 8, 2304).sum(1, dtype=torch.float32).bfloat16()
    actual = combine(down, torch.empty_like(expected))
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
