"""Check the full-width FP32 chain against an independent serial reference."""

import pytest


@pytest.mark.parametrize("outputs", [1, 2])
def test_serial_head(outputs):
    import torch

    from scripts.nano_head_layout import OPTIONS, WIDTH, _head, arrange, tile

    block = tile(outputs)
    rng = torch.Generator().manual_seed(322)
    x = torch.randn(1, WIDTH, generator=rng).bfloat16()
    weight = torch.randn(2 * block, WIDTH, generator=rng).bfloat16()
    # With left-to-right FP32 rounding row 0 loses its unit, row 1 keeps it.
    x[0, :3] = 1
    weight[:2].zero_()
    weight[0, :3] = torch.tensor([2**24, 1, -(2**24)])
    weight[1, :3] = torch.tensor([2**24, -(2**24), 1])
    expected = torch.zeros(2 * block)
    products = (x.float() * weight.float()).T.contiguous()
    for col in products:
        expected.add_(col)
    assert expected[:2].tolist() == [0, 1]
    row = x.cuda().view(torch.uint16)
    packed = arrange(weight.cuda(), outputs).view(torch.uint16)
    guard = torch.full((2 * block + 8,), 3.0, device="cuda")
    for reads in (16, 32):
        result = guard[4:-4]
        result.fill_(float("nan"))
        obj = _head[(2,)](row, packed, result, WIDTH, block, reads, **OPTIONS)
        assert not obj.n_spills
        assert torch.equal(result.cpu().view(torch.int32), expected.view(torch.int32))
        assert torch.all(guard[:4] == 3) and torch.all(guard[-4:] == 3)
