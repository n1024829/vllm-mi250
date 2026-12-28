"""Eager Nano TP2 diagnostic only. Loaded by the post-reduction trial."""

import triton
import triton.language as tl


@triton.jit
def rounded_combine(Down, Gains, Out):
    # Same ten-slot order as mistral5_ops.combine. The stock all-reduce
    # has completed in FP32. Retain its BF16 store boundary in registers.
    col = tl.program_id(1) * 256 + tl.arange(0, 256)
    acc = tl.full((256,), 0.0, tl.float32)
    for i in tl.static_range(10):
        gain = tl.load(Gains + i)
        x = tl.load(Down + i * 768 + col).to(tl.bfloat16)
        acc += tl.where(gain == 0.0, 0.0, x.to(tl.float32) * gain)
    tl.store(Out + col, acc.to(tl.bfloat16))
