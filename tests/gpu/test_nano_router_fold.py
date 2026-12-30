"""One MI210, exact projection and selection on aligned and offset banks."""

import pytest


@pytest.mark.parametrize("offset", [0, 1])
@pytest.mark.parametrize("ties", [False, True])
def test_ordered_router_fold(offset, ties):
    import numpy as np
    import torch

    from scripts.nano_router_fold import launch
    from vllm_cdna2.models.mistral5_nano import ordered_panel, ordered_router_fused
    from vllm_cdna2.models.mistral5_nano.ordered_router import ordered_route

    rng = torch.Generator(device="cuda").manual_seed(281)

    def bank(size, dtype):
        return torch.randn(size + offset, device="cuda", generator=rng).to(dtype)[offset:]

    x = bank(3072, torch.bfloat16).view(1, -1)
    w = bank(512 * 3072, torch.bfloat16).view(512, -1)
    bias = bank(512, torch.float32)
    if ties:
        w.zero_()
        bias.zero_()
        bias[:9] = 0.1
        bias[10] = torch.finfo(torch.float32).eps
    else:
        w[:3] = 0
        for row, indices in enumerate(((0, 1, 2), (0, 320, 640), (2559, 2560, 2816))):
            for col, value in zip(indices, (2**24, 1, -(2**24)), strict=True):
                x[0, col], w[row, col] = 1, value
    inputs = x, w, bias
    saved = [t.clone() for t in inputs]
    logits = ordered_panel.router_logits(x, w)
    expected, ids = ordered_router_fused.launch(logits, bias)
    ref, chosen = ordered_route(logits, bias, vector_exp=True)
    words = expected.view(torch.int32)
    assert torch.equal(ids, chosen) and torch.equal(words, ref.view(torch.int32))
    if ties:
        assert ids.tolist() == [[*range(9), 10]]
    else:
        assert logits[0, :3].eq(0).all()
    products = (w.float() * x.float()).cpu().numpy()
    panels = np.split(products, [320 * i for i in range(1, 9)] + [2816], axis=1)
    # Start with +0 just as the kernel does, including for all-negative zero inputs.
    partials = np.stack([np.cumsum(np.pad(g, ((0, 0), (1, 0))), axis=1)[:, -1] for g in panels])
    gains, selected, parts, scores = launch(*inputs, audit=True)
    np.testing.assert_array_equal(parts.cpu().numpy().view("i4"), partials.view("i4"))
    assert torch.equal(scores.view(torch.int32), logits.view(torch.int32))
    for values, indices in ((gains, selected), launch(*inputs)):
        assert torch.equal(indices, ids) and torch.equal(values.view(torch.int32), words)
    for tensor, original in zip(inputs, saved, strict=True):
        assert torch.equal(tensor.view(torch.uint8), original.view(torch.uint8))
    with pytest.raises(ValueError):
        launch(x.expand(2, -1), w, bias)
    with pytest.raises(ValueError):
        launch(x, w, bias.bfloat16())
