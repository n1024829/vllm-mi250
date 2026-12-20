"""Triton CPU interpreter against independent E2M1 decoding and four FP32 sums."""

from collections import Counter
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from vllm_cdna2.models.mistral5 import mistral5_fast as fast
from vllm_cdna2.models.mistral5 import mistral5_ops as ops
from vllm_cdna2.models.mistral5_nano.candidate import Ordered
from vllm_cdna2.models.mistral5_nano.ordered_mx import _accumulate, _weights, projector
from vllm_cdna2.models.mistral5_nano.weights import Bank

OPTS = dict(num_warps=1, num_stages=1, enable_fp_fusion=False)


@triton.jit
def partials(X, W, S, Decoded, Converted, Out, B: tl.constexpr, K: tl.constexpr):
    rows = tl.arange(0, B)[:, None].to(tl.int64)
    sums = tl.full((B, 4), 0.0, tl.float32)
    for start in range(0, K, 32):
        w = _weights(W, S, rows, start, K, B, 32, "packed")
        tl.store(Decoded + rows * K + start + tl.arange(0, 32)[None, :], w)
        tl.store(Converted + rows * K + start + tl.arange(0, 32)[None, :], w.to(tl.float32))
        a = tl.load(X + start + tl.arange(0, 32))
        sums = _accumulate(sums, w, a, B)
    tl.store(Out + rows * 4 + tl.arange(0, 4)[None, :], sums)


def reference(a, w):
    sums = torch.zeros((*w.shape[:-1], 4))
    products = a.float().unsqueeze(-2) * w.float()
    for cols in products.split(4, dim=-1):
        sums += cols
    return sums


def truncate(x):
    # The pinned interpreter truncates stores. Device acceptance requires BF16 RNE.
    return (x.contiguous().view(torch.int32) & -65536).view(torch.float32).bfloat16()


def check_partials():
    raw = torch.arange(256, dtype=torch.uint8).repeat(2).reshape(16, 32)
    scales = torch.full((16, 2), 127, dtype=torch.uint8)
    scales[0] = torch.tensor([0, 1])
    scales[1] = torch.tensor([253, 254])
    raw[1].fill_(0x91)
    a = torch.randn(64).bfloat16()
    a[:8] = torch.tensor([2**25, 1, -(2**25), 0, 1, 0, 0, 0])
    raw[2].zero_()
    raw[2, :4] = 0x22
    a[32:] *= 2**-8
    raw[1, :16].zero_()
    decoded = torch.empty(16, 64, dtype=torch.bfloat16)
    out = torch.empty(16, 4)
    converted = torch.empty(16, 64)
    partials[(1,)](a, raw, scales, decoded, converted, out, 16, 64, **OPTS)
    expected = fast._decode_pairs(raw, scales)
    assert torch.equal(decoded.view(torch.int16), expected.view(torch.int16))
    # Interpreter-only BF16 promotion for these three subnormal magnitudes.
    # Keep the independent decoded-word comparison above exact.
    promoted = expected.float()
    tiny = torch.finfo(torch.float32).tiny
    promoted[promoted.abs() <= tiny / 2] = 0
    edge = promoted.abs() == tiny * 0.75
    promoted[edge] = promoted[edge].sign() * (tiny / 2)
    assert torch.equal(converted, promoted)
    assert torch.equal(out, reference(a, promoted))
    assert out[2].tolist() == [2**25, 1, -(2**25), 0]
    assert sum(out[2]) == 0


def project(ids, repeat, n, tile, reuse):
    r = ids.numel()
    k = 64
    x = torch.randn(r // repeat, k).bfloat16()
    w = torch.randint(256, (512, n, k // 2), dtype=torch.uint8)
    s = torch.randint(116, 136, (512, n, k // 32), dtype=torch.uint8)
    out = torch.full((r, n), torch.nan, dtype=torch.bfloat16)
    target = object.__new__(Ordered)
    target.expert_dispatch = Counter()
    target.expert_reuse = reuse
    routes = target.expert_routes(ids)
    run = projector(
        experts=True, four=True, max_rows=512, expert_tile=tile, reuse=reuse, dispatch=target.expert_dispatch
    )
    # Exercise the actual dispatch and grid. Only the device check is stubbed.
    with patch.object(torch.Tensor, "is_cuda", True):
        run(x, w, s, ids, out, "packed", repeat=repeat, routing=routes)
    paired = reuse and len(ids) > 16
    selected = tile if len(ids) == 1 and n % tile == 0 else 16
    assert target.expert_dispatch == ({"pairs": 1, "sort": 1} if paired else {f"tile{selected}": 1})
    decoded = fast._decode_pairs(w.flatten(0, 1), s.flatten(0, 1)).reshape(512, n, k)
    parts = reference(x.repeat_interleave(repeat, 0), decoded[ids.flatten().long()])
    expected = truncate(sum(parts.unbind(-1)))
    assert torch.equal(out, expected)
    return out


def check_routes(ids):
    before = ids.clone()
    gains = torch.rand(ids.shape)
    gains[::2, 3] = 0
    original = gains.clone()
    project(ids, 10, 16, 32, True)
    down = project(ids, 1, 16, 32, True)
    out = torch.empty(len(ids), 16, dtype=torch.bfloat16)
    ops.combine[(len(ids), 1)](down, gains, out, 16, 16, **OPTS)
    expected = sum((down.reshape(len(ids), 10, 16).float() * gains[..., None]).unbind(1))
    assert torch.equal(out, truncate(expected))
    assert torch.equal(ids, before) and torch.equal(gains, original)


def check_block(ids):
    bank = Bank("cpu", 0, 1, False)
    for part in ("w1", "w2"):
        bank.values[f"experts.{part}.weight"] = torch.randint(256, (512, 32, 16), dtype=torch.uint8)
        bank.values[f"experts.{part}.weight_scale"] = torch.randint(121, 128, (512, 32, 1), dtype=torch.uint8)
    x = torch.randn(len(ids), 32).bfloat16()
    gains = torch.rand(ids.shape)
    outputs = []
    for reuse in (False, True):
        target = object.__new__(Ordered)
        target.expert_dispatch = Counter()
        target.expert_reuse = reuse
        target.project = projector(
            experts=True, four=True, max_rows=512, reuse=reuse, dispatch=target.expert_dispatch
        )
        bank.ordered = target
        with patch.object(torch.Tensor, "is_cuda", True):
            outputs.append(bank.partial(x, ids, gains, ""))
        assert target.expert_dispatch == ({"sort": 1, "pairs": 2} if reuse else {"tile16": 2})
    assert outputs[0].any() and torch.equal(*outputs)


torch.manual_seed(12)
check_partials()
base = torch.arange(10, dtype=torch.int32).reshape(1, 10)
for tile in (8, 16, 32):
    for repeat in (1, 10):
        project(base, repeat, 32, tile, True)
project(base, 10, 48, 32, True)
project(base.repeat(2, 1), 1, 16, 8, True)
project(base.repeat(17, 1), 10, 16, 8, False)
check_routes(base.repeat(17, 1))
skew = base.repeat(17, 1)
skew[:, 0] = 511
skew[:, 1:] = torch.arange(153, dtype=torch.int32).reshape(17, 9)
check_routes(skew)
check_block(skew)
check_routes(torch.randperm(512, dtype=torch.int32)[:170].reshape(17, 10))
check_routes(torch.randint(0, 7, (17, 10), dtype=torch.int32))
