"""One-device checks for explicit Nano QKV contraction and ordered rollback."""

import re

import pytest


@pytest.mark.parametrize("width", [3072, 4608, 9216])
@pytest.mark.parametrize("rows,offset", [(17, 1), (384, 0), (504, 0), (512, 0)])
def test_exact_projection(width, rows, offset):
    import torch

    from scripts.nano_bounded_fma import project
    from vllm_cdna2.models.mistral5_nano.ordered_mv import project as ordered

    rng = torch.Generator(device="cuda").manual_seed(380)

    def inputs(n):
        values = torch.randn(n * 3072 + offset, device="cuda", generator=rng)
        return values.bfloat16()[offset:].view(n, 3072)

    x, w = inputs(rows), inputs(width)
    # Within one of the eight independent lanes, a tree change loses the final 1.
    x[0].zero_()
    x[0, :32:8] = x.new_tensor([2**26, 1, -(2**26), 1])
    w[0].fill_(1)
    x[1, :4] = x.new_tensor([0.0, -0.0, 2.0**-56, -(2.0**56)])
    w[1, :4] = x[1, :4]
    a, selected, control = project(x, w, guarded=False)
    assert not selected and not control.n_spills
    assert a[0, 0].item() == 1
    b, selected, trial = project(x, w, guarded=True)
    assert selected and not trial.n_spills
    assert re.search(r"^\s*v_(?:pk_)?fma_f32", trial.asm["amdgcn"], re.MULTILINE)
    assert torch.isfinite(b).all()
    assert torch.equal(a.view(torch.int32), b.view(torch.int32))
    rollback = ordered(x, w, tile_tokens=16, qkv=True)
    assert torch.equal(rollback.view(torch.int16), b.bfloat16().view(torch.int16))


@pytest.mark.parametrize("side", ["activation", "weight"])
@pytest.mark.parametrize("value", [2.0**-75, -(2.0**64), float("inf"), float("nan")])
def test_last_word_rejects_contraction(side, value):
    import torch

    from scripts.nano_bounded_fma import project

    x = torch.ones((17, 3072), device="cuda", dtype=torch.bfloat16)
    w = x.new_ones((3072, 3072))
    operand = x if side == "activation" else w
    operand[-1, -1] = value
    expected, _, control = project(x, w, guarded=False)
    actual, selected, trial = project(x, w, guarded=True)
    assert not selected and trial.asm["hsaco"] == control.asm["hsaco"]
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
