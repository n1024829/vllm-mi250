"""Exact words, including ties and the masked final wave of the indexer."""

import pytest


@pytest.mark.parametrize("width", (768, 1536, 3072))
def test_projection_midpoints(width):
    import torch

    from scripts.nano_projection_store import project
    from vllm_cdna2.models.mistral5_nano import ordered_mv as ref

    # The first three lanes sum exactly. Cover odd/even low words and carry to 2.0.
    weights = [
        [sign * (1 + high / 128), sign * 2**-8, sign * delta * 2**-23]
        for sign in (-1, 1)
        for high in (0, 1, 126, 127)
        for delta in (-1, 0, 1)
    ]
    n = len(weights)
    x = torch.ones((1, width), device="cuda", dtype=torch.bfloat16)
    w = torch.zeros((n, width), device=x.device, dtype=x.dtype)
    w[:, :3] = torch.tensor(weights, device=x.device, dtype=x.dtype)
    expected = torch.tensor([[sum(v) for v in weights]], dtype=x.dtype, device="cpu").to(x.device)
    reference = ref.project(x, w)
    assert torch.equal(reference.view(torch.int16), expected.view(torch.int16))
    actual, kernel = project(x, w)
    assert kernel.n_spills == 0
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("rows", (1, 4, 7, 9))
def test_projection_mask(rows):
    import torch

    from vllm_cdna2.models.mistral5_nano import ordered_mv as ref

    width = 3072
    x = torch.ones((1, width), device="cuda", dtype=torch.bfloat16)
    w = torch.full((rows, width), 0.5, device=x.device, dtype=x.dtype)
    storage = x.new_full((rows + 16,), -1)
    ref.ordered_mv[((rows + 7) // 8, 1)](
        x.view(torch.uint16),
        w.view(torch.uint16),
        storage[8:],
        rows,
        width,
        num_warps=1,
        num_stages=1,
        enable_fp_fusion=False,
    )
    expected = torch.full_like(storage, -1)
    expected[8 : 8 + rows] = width // 2
    assert torch.equal(storage.view(torch.int16), expected.view(torch.int16))
