"""Check the eager activation cast independently of GPU execution."""

import math

import pytest
import torch

from tests.helpers.nano_mx_input import LEVELS, group, inputs, oracle, prepared, rounded
from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu


def test_scalar_boundaries():
    assert LEVELS[:2] == (0, 2**-9) and LEVELS[-2:] == (416, 448)
    assert rounded(512) == 448 and rounded(-512) == -448
    assert math.copysign(1, rounded(-(2**-10))) == -1
    for i, (a, b) in enumerate(zip(LEVELS, LEVELS[1:])):
        tie = (a + b) / 2
        assert rounded(tie) == (a if i % 2 == 0 else b)
        assert rounded(math.nextafter(tie, a)) == a
        assert rounded(math.nextafter(tie, b)) == b
    # The largest finite BF16 rounds past BF16 range. Never count that
    # group as a finite success or send it to model replay.
    assert group([torch.finfo(torch.bfloat16).max] * 32)[0] == 2**128


@pytest.mark.parametrize("mode", ["direct", "dense", "routed"])
def test_eager_words(mode):
    raw, _ = prepared(inputs(2, 4096), mode)
    result = cpu.mx_input(raw)
    assert torch.equal(result.view(torch.int16), oracle(raw).view(torch.int16))
