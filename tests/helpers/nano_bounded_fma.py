"""Exhaust the BF16 input alphabet in the CPU interpreter."""

import torch
import triton
import triton.language as tl

from scripts.nano_bounded_fma import _outside, _reject


@triton.jit
def probe(Words, Result):
    idx = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    tl.store(Result + idx, _outside(tl.load(Words + idx)).to(tl.int32))


bits = torch.arange(65536).to(torch.uint16)
values = bits.view(torch.bfloat16).float().abs()
accepted = (values == 0) | ((values >= 2.0**-56) & (values <= 2.0**56))
actual = torch.empty_like(values, dtype=torch.int32)
probe[(64,)](bits, actual)
assert torch.equal(actual, (~accepted).int())
flag = torch.zeros(1, dtype=torch.int32)
for word, expected in ((0x8000, 0), (0x2380, 0), (0xDB80, 0), (0x237F, 1), (0, 1)):
    panel = torch.zeros(3072, dtype=torch.uint16)
    panel[-1] = word
    _reject[(3,)](panel, flag, 1024, num_warps=4)
    assert flag.item() == expected
