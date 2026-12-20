"""Distinguish FP32 selector accumulation from an extra BF16 rounding."""

from vllm_cdna2.models.inkling2_mini.dflash import cap_edges


def test_dflash2_close_candidates(gfx90a):
    from vllm.model_executor.models.qwen3_dflash2 import _score_edges

    torch, _ = gfx90a
    pred = torch.ones(16, 256, dtype=torch.bfloat16)
    succ = torch.zeros_like(pred)
    succ[0, :2] = torch.tensor([1.0, 1 / 256])
    ids = torch.arange(16).repeat(1, 7, 1)
    unary = torch.zeros(1, 7, 16)
    unary[..., 1] = 1 + 1 / 512
    hidden = torch.ones(1, 7, 256, dtype=torch.bfloat16)
    anchor = torch.tensor([3])
    inputs = (pred, succ, ids, unary, hidden, anchor)
    # CPU einsum returns BF16 before adding unary. The Triton dot should
    # preserve the extra 1/256 until after the FP32 addition.
    cpu = _score_edges(*inputs, 16)
    assert (cpu.argmax(-1) == 1).all()
    gpu = _score_edges(*(x.cuda() for x in inputs), 16).cpu()
    expected = unary[:, :, None, :].expand_as(gpu).clone()
    expected[..., 0] += 1 + 1 / 256
    torch.testing.assert_close(gpu, expected, rtol=0, atol=0)
    assert (cap_edges(gpu).argmax(-1) == 0).all()
