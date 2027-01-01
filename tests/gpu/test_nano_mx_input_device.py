"""Check installed preparation at expert and dense widths plus a partial launch tile."""

import pytest


@pytest.mark.parametrize(
    "mode,rows,width",
    [
        ("direct", 1, 768),
        ("direct", 1, 3072),
        ("routed", 2, 4096),
        ("dense", 2, 4096),
        ("direct", 3, 288),
    ],
)
def test_preparation_words(mode, rows, width):
    import torch

    from tests.helpers.nano_mx_input import inputs, oracle, prepared
    from vllm_cdna2.models.mistral5 import mistral5_launch as launch

    raw = inputs(rows, width)
    operand, table = prepared(raw, mode)
    expected = oracle(operand).view(torch.int16)
    x, lut = raw.cuda(), table.cuda()
    guard = torch.full((raw.numel() + 2,), -1, device=x.device, dtype=torch.int16)
    out = guard[1:-1].view(torch.bfloat16).view_as(x)
    for sentinel in (0x1234, 0x4321):
        guard[1:-1].fill_(sentinel)
        launch.prepare(x, lut, out, activate=mode != "direct", mx=True)
        words = out.view(torch.int16).cpu()
        assert torch.equal(words, expected), (words != expected).nonzero()[:8]
        assert guard[0].item() == guard[-1].item() == -1
        for before, after in ((raw, x), (table, lut)):
            assert torch.equal(before.view(torch.int16), after.view(torch.int16).cpu())
