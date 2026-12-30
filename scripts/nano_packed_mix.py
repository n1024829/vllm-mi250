"""One-query 4K packed attention experiment for Nano #319."""

from contextlib import contextmanager
from unittest.mock import patch

import triton
import triton.language as tl

from vllm_cdna2.models.mistral5_nano import prefill_attention as attention
from vllm_cdna2.models.mistral5_nano.ordered_device import OPTS
from vllm_cdna2.models.mistral5_nano.prefill_attention import _product as original

UNROLLS = (8, 16, 32)


@triton.jit
def _mix(A, B, Out, Lengths, U: tl.constexpr):
    # At full TOP every head uses the serial chain. Keep the existing paired
    # edge reductions and tail masking for shorter histories on the same graph.
    if tl.load(Lengths) == 2048:
        h = tl.program_id(1)
        col = tl.program_id(2) * 64 + tl.arange(0, 64)
        acc = tl.full((64,), 0.0, tl.float32)
        for start in range(0, 2048, U):
            weights = ()
            values = ()
            for j in tl.static_range(U):
                weights += (tl.load(A + h * 2048 + start + j),)
                values += (tl.load(B + (start + j) * 256 + col),)
            for j in tl.static_range(U):
                acc = tl.fma(values[j], weights[j], acc)
        tl.store(Out + h * 256 + col, (acc + 0.0).to(tl.bfloat16))
    else:
        original(A, B, Out, Lengths, 2048, False)


@contextmanager
def selected(unroll):
    """Substitute only the value product during isolated one-query graph capture."""
    if type(unroll) is not int or unroll not in UNROLLS or attention._product is not original:
        raise ValueError("Expected an unmodified packed attention product and a supported unroll")

    class Products:
        def __getitem__(self, grid):
            def launch(a, b, out, lengths, width, score, **opts):
                if width != 2048 or grid != (1, 16, 32 if score else 4) or opts != OPTS:
                    raise ValueError("Expected one 2048-key packed query")
                if score:
                    return original[grid](a, b, out, lengths, width, score, **opts)
                return _mix[grid](a, b, out, lengths, unroll, **opts)

            return launch

    with patch.object(attention, "_product", Products()):
        yield
