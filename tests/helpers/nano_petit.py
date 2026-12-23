"""CPU interpreter checks for the Nano projector, including actual W1/W2 reduction lengths."""

from unittest.mock import patch

import torch
import triton
import triton.language as tl

from vllm_cdna2.models.mistral5 import mistral5_fast as fast
from vllm_cdna2.models.mistral5_nano import weights
from vllm_cdna2.models.mistral5_nano.candidate import Ordered, Tables
from vllm_cdna2.models.mistral5_nano.ordered_mx import _expert_four, _expert_sums, _weights

OPTS = dict(num_warps=1, num_stages=1, enable_fp_fusion=False)


@triton.jit
def inspect_sums(X, W, S, Ids, Out, K: tl.constexpr, N: tl.constexpr, B: tl.constexpr, REPEAT: tl.constexpr):
    sums = _expert_sums(X, W, S, Ids, K, N, REPEAT, B, True)
    rows = tl.program_id(0) * N + tl.program_id(1) * B + tl.arange(0, B)
    tl.store(Out + rows[:, None] * 4 + tl.arange(0, 4)[None, :], sums)


@triton.jit
def inspect_words(W, S, Out, B: tl.constexpr):
    rows = tl.program_id(0) * B + tl.arange(0, B)[:, None]
    w = _weights(W, S, rows, 0, 32, B, 32, "packed")
    tl.store(Out + rows * 32 + tl.arange(0, 32)[None, :], w)


def check_decode(b):
    # Include all 256 bytes at each end of the scale domain and both signs of zero.
    raw = torch.arange(256, dtype=torch.uint8).reshape(16, 16).repeat(2, 4)
    codes = torch.tensor([0, 1, 127, 254], dtype=torch.uint8).expand(32, -1).contiguous()
    packed = weights.tile_expert(raw, b, scales=False).contiguous()
    scales = weights.tile_expert(codes, b, scales=True).contiguous()
    words = torch.empty(32 // b, 4, b, 32, dtype=torch.bfloat16)
    inspect_words[(128 // b,)](packed, scales, words, b, **OPTS)
    expected = fast._decode_pairs(raw, codes)
    assert torch.equal(
        words.transpose(1, 2).reshape_as(expected).view(torch.int16), expected.view(torch.int16)
    )


def check_projection(b, k, repeat):
    # Two output tiles, two experts, exercise the second slot's distinct W2 row.
    n = 2 * b
    raw = torch.randint(256, (2, n, k // 2), dtype=torch.uint8)
    scales = torch.randint(115, 130, (2, n, k // 32), dtype=torch.uint8)
    packed = torch.stack([weights.tile_expert(w, b, scales=False) for w in raw])
    codes = torch.stack([weights.tile_expert(s, b, scales=True) for s in scales])
    ids = torch.tensor([1, 0], dtype=torch.int32)
    x = torch.randn(1 if repeat == 10 else 2, k).bfloat16()
    parts = torch.empty(2, n, 4)
    inspect_sums[(2, 2)](x, packed, codes, ids, parts, k, n, b, repeat, **OPTS)
    expected = torch.zeros_like(parts)
    decoded = torch.stack([fast._decode_pairs(raw[i], scales[i]) for i in ids.tolist()])
    for group in (x[:, None, :].float() * decoded.float()).split(4, -1):
        expected += group
    assert torch.equal(parts.view(torch.int32), expected.view(torch.int32))
    out = torch.empty(2, n, dtype=torch.bfloat16)
    baseline = torch.empty_like(out)
    _expert_four[(2, 2)](x, packed, codes, ids, out, k, n, repeat, b, True, **OPTS)
    _expert_four[(2, n // 16)](x, raw, scales, ids, baseline, k, n, repeat, 16, False, **OPTS)
    assert torch.equal(out.view(torch.int16), baseline.view(torch.int16))
    if b == 32:
        for width in (8, 16, 32):
            out.fill_(float("nan"))
            _expert_four[(2, n // width)](x, packed, codes, ids, out, k, n, repeat, width, True, 32, **OPTS)
            assert torch.equal(out.view(torch.int16), baseline.view(torch.int16))
    # Triton's CPU interpreter truncates BF16 stores. Check the pre-cast FP32
    # reduction against the independent sums before applying that convention.
    acc = sum(expected.unbind(-1))
    assert torch.equal(out.view(torch.int16), (acc.view(torch.int32) >> 16).short())


def check_block():
    # Use the actual loader, dispatch and five launches, including both MX
    # preparations and the ordered ten-gain combine. Exercise the last expert.
    specs, data = {}, {}
    for i in range(512):
        for part, n, k in ((1, 64, 32), (2, 32, 64)):
            for suffix, cols, lo, hi in (("weight", k // 2, 0, 256), ("weight_scale", k // 32, 121, 127)):
                key = f"layers.5.experts.{i}.w{part}.{suffix}"
                specs[key] = ("U8", (n, cols), part - 1)
                data[key] = torch.randint(lo, hi, (n, cols), dtype=torch.uint8)
    ids = torch.arange(170, dtype=torch.int32).reshape(17, 10)
    ids[:, 0] = 511
    gains = torch.rand(17, 10)
    gains[:, 2] = 0
    x = torch.randn(17, 32).bfloat16()
    reference = {}
    for tiles in ((0, 0), (8, 0), (0, 32), (16, 16), (32, 8), (8, 32)):
        bank = weights.Bank("cpu", 0, 1, False, tiles)
        with patch.object(weights, "schema", return_value=specs):
            bank.load(data.items())
        # Only the unrelated recurrence tables are absent from this fixture.
        with (
            patch.object(Tables, "__init__", lambda self, *a, **kw: None),
            patch.object(Tables, "writer", range(72), create=True),
            patch.object(Tables, "decay", range(32), create=True),
        ):
            bank.ordered = Ordered(bank, prefill=False)
        for rows in [1, 17] if tiles in ((0, 0), (8, 32)) else [1]:
            for changed in (False, True):
                routes = ids[:rows].flip(1) if changed else ids[:rows]
                with patch.object(torch.Tensor, "is_cuda", True):
                    result = bank.partial(x[:rows], routes, gains[:rows], "layers.5.")
                assert result.isfinite().all() and result.any()
                if tiles == (0, 0):
                    reference[rows, changed] = result
                else:
                    assert torch.equal(result.view(torch.int16), reference[rows, changed].view(torch.int16))
        count = 4 if tiles in ((0, 0), (8, 32)) else 2
        expected = {("w1", tiles[0]): count, ("w2", tiles[1]): count} if any(tiles) else {}
        assert bank.ordered.petit_dispatch == expected
    assert not torch.equal(reference[1, False], reference[1, True])


torch.manual_seed(218)
for width in (8, 16, 32):
    check_decode(width)
    check_projection(width, 768, 10)
    check_projection(width, 4096, 1)
check_block()
