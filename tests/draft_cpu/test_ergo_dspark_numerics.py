"""Cancellation, masking and precision controls for the isolated CPU attention candidate."""

import math

import pytest
import torch

from vllm_cdna2.models.ergo.ergo_dspark_numerics import _exp, _multiply, _two_sum, compensated, screen


def test_float32_roundoff_terms_and_range_reduction():
    high = torch.tensor([2**28, -(2**25), 1.0])
    low = torch.tensor([1.0, -1.0, 2.0**-27])
    a, b = _two_sum(high, low)
    assert torch.equal(a, high) and torch.equal(b, low)
    # Nontrivial products retain all bits of both FP32 inputs in these normal ranges.
    x = torch.tensor([1.0001, 801.125, -0.000561])
    y = torch.tensor([2.003, -405.06, 1000.0007])
    a, b = _multiply((x, 0.0), (y, 0.0))
    assert torch.equal(a.double() + b.double(), x.double() * y.double())
    z = torch.linspace(-38, 0, 1025)
    a, b = _exp((z, 0.0))
    assert a.dtype == b.dtype == torch.float32
    torch.testing.assert_close(a.double() + b.double(), z.double().exp(), atol=0, rtol=1e-12)


def test_cancellation_in_dot_and_weighted_sum():
    # Exact score difference of 1/sqrt(128) even when separated by two much larger terms.
    q = torch.zeros(1, 1, 128, dtype=torch.bfloat16)
    k = torch.zeros(2, 1, 128, dtype=q.dtype)
    q[0, 0, :3] = torch.tensor([8192, 1, -8192])
    k[1, 0, :3] = torch.tensor([8192, 1, 8192])
    v = torch.zeros_like(k)
    v[1] = 1
    expected = 1 / (1 + math.exp(-(128**-0.5)))
    assert torch.equal(compensated(q, k, v, 2), torch.full((1, 1, 128), expected))
    k = torch.zeros(3, 1, 128, dtype=q.dtype)
    v = torch.tensor([2**28, 1, -(2**28)], dtype=q.dtype)[:, None, None].expand_as(k)
    assert torch.equal(compensated(q, k, v, 3), torch.full((1, 1, 128), 1 / 3))
    with pytest.raises(ValueError, match="CPU BF16"):
        compensated(q.float(), k, v, 3)


def test_center_before_scale_when_scores_share_the_same_high_component():
    # 2**36 and 2**36+32 have the same rounded FP32 high part. The low
    # component determines the softmax. The masked-out future key is larger.
    q = torch.zeros(2, 1, 128, dtype=torch.bfloat16)
    k = torch.zeros(3, 1, 128, dtype=q.dtype)
    q[:, :, :2] = torch.tensor([2**18, 1])
    k[:, :, 0] = 2**18
    k[1, 0, 1], k[2, 0, 1] = 32, 4000
    v = torch.zeros_like(k)
    v[1] = 1
    y = compensated(q, k, v, 3)
    assert torch.equal(y[0], torch.full_like(y[0], 1 / (1 + math.exp(-32 / math.sqrt(128)))))
    assert not y[1].any()


@pytest.mark.parametrize("window", [1, 5, 32768])
def test_grouped_masks_and_future_token_control(window):
    gen = torch.Generator().manual_seed(20261214)
    q, k, v = [
        (torch.randn(rows, heads, 128, generator=gen) * scale).bfloat16()
        for rows, heads, scale in ((8, 8, 2), (17, 2, 2), (17, 2, 25000))
    ]
    actual, stats = screen(q, k, v, window, use_cropped=False)
    independent, _ = screen(q, k, v, window, use_cropped=True)
    assert stats["compensated"]["outside"] == 0 and torch.equal(actual, independent)
    expected = compensated(q, k, v, window)
    v[-1].neg_()
    altered = compensated(q, k, v, window)
    assert torch.equal(expected[:-1], altered[:-1])
    assert not torch.equal(expected[-1], altered[-1])
