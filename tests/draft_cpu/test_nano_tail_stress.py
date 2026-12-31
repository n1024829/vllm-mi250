"""Verify the stress operands independently of grouped execution."""

import pytest
import torch

from scripts.nano_tail_stress import operands
from vllm_cdna2.models.mistral5.mistral5_cpu import mx_input


@pytest.mark.parametrize("k,n", [(768, 4096), (4096, 768)])
def test_half_ulp_cancellation(k, n):
    x, w, s = operands(k, n)
    assert torch.equal(x, mx_input(x)) and (s == 127).all()
    # Read the low nibble at the live multiples of four.
    assert not x.reshape(-1, 4)[:, 1:].any()
    assert set((w[0, ::2] & 15).tolist()) == {2, 10}
    terms = x[::4].float() * torch.where((w[0, ::2] & 15) == 2, 1.0, -1.0)
    serial = torch.tensor(0.0)
    for term in terms:
        serial += term
    assert serial.item() == 2.0**-6 + 2.0**-14
    assert serial.bfloat16().item() == 2.0**-6
    assert terms.double().sum().bfloat16().item() > 2.0**-6
