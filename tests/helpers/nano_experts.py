"""Triton CPU interpreter against independent E2M1 decoding and four FP32 sums."""

from collections import Counter
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from vllm_cdna2.models.mistral5 import mistral5_fast as fast
from vllm_cdna2.models.mistral5 import mistral5_ops as ops
from vllm_cdna2.models.mistral5_nano import weights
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
        experts=True,
        four=True,
        max_rows=512,
        expert_tile=tile,
        reuse=reuse,
        expert_dispatch=target.expert_dispatch,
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
    # Real changed and restored routes through the interpreter kernels.
    changed = torch.roll(before, 1, dims=1)
    assert not torch.equal(changed, before)
    project(changed, 10, 16, 32, True)
    project(changed, 1, 16, 32, True)
    project(before, 10, 16, 32, True)
    project(before, 1, 16, 32, True)
    assert torch.equal(ids, before)


def check_block(ids):
    bank = Bank("cpu", 0, 1, False)
    for part in ("w1", "w2"):
        bank.values[f"experts.{part}.weight"] = torch.randint(256, (512, 32, 16), dtype=torch.uint8)
        bank.values[f"experts.{part}.weight_scale"] = torch.randint(121, 128, (512, 32, 1), dtype=torch.uint8)
    x = torch.randn(len(ids), 32).bfloat16()
    gains = torch.rand(ids.shape)
    before = ids.clone()
    changed = torch.roll(before, 1, dims=1)
    assert not torch.equal(changed, before)

    def run(routes, reuse):
        target = object.__new__(Ordered)
        target.expert_dispatch = Counter()
        target.expert_reuse = reuse
        target.project = projector(
            experts=True, four=True, max_rows=512, reuse=reuse, expert_dispatch=target.expert_dispatch
        )
        bank.ordered = target
        with patch.object(torch.Tensor, "is_cuda", True):
            out = bank.partial(x, routes, gains, "")
        assert target.expert_dispatch == ({"sort": 1, "pairs": 2} if reuse else {"tile16": 2})
        return out

    original = [run(before, reuse) for reuse in (False, True)]
    assert original[0].any() and torch.equal(*original)
    changed_out = [run(changed, reuse) for reuse in (False, True)]
    assert changed_out[0].any() and torch.equal(*changed_out)
    assert not torch.equal(original[0], changed_out[0])
    restored = [run(before, reuse) for reuse in (False, True)]
    assert torch.equal(*restored)
    assert torch.equal(original[0].view(torch.int16), restored[0].view(torch.int16))
    assert torch.equal(ids, before)


def check_tiled_block():
    # Reuse sorted owners across a Petit 32-column storage layout.
    hidden, latent = 64, 32
    ids = torch.arange(10, dtype=torch.int32).repeat(17, 1)
    ids[1:] = ids[1:].roll(1, 1)
    gains = torch.rand(17, 10)
    x = torch.randn(17, latent).bfloat16()
    raw_up = torch.randint(0, 256, (512, hidden, latent // 2), dtype=torch.uint8)
    scale_up = torch.randint(121, 128, (512, hidden, latent // 32), dtype=torch.uint8)
    raw_down = torch.randint(0, 256, (512, latent, hidden // 2), dtype=torch.uint8)
    scale_down = torch.randint(121, 128, (512, latent, hidden // 32), dtype=torch.uint8)
    outputs = []
    for tiles in ((0, 0), (32, 32), (8, 32)):
        bank = Bank("cpu", 0, 1, False, tiles)
        for part, raw, scale in (("w1", raw_up, scale_up), ("w2", raw_down, scale_down)):
            if any(tiles):
                width = tiles[0 if part == "w1" else 1]
                raw = torch.stack([weights.tile_expert(t, width, scales=False) for t in raw])
                scale = torch.stack([weights.tile_expert(t, width, scales=True) for t in scale])
            bank.values[f"experts.{part}.weight"] = raw
            bank.values[f"experts.{part}.weight_scale"] = scale
        target = object.__new__(Ordered)
        target.expert_dispatch = Counter()
        target.petit_dispatch = Counter()
        target.expert_reuse = True
        target.project = projector(
            experts=True,
            four=True,
            max_rows=512,
            tiles=tiles,
            dispatch=target.petit_dispatch if any(tiles) else None,
            reuse=True,
            expert_dispatch=target.expert_dispatch,
        )
        bank.ordered = target
        with patch.object(torch.Tensor, "is_cuda", True):
            result = bank.partial(x, ids, gains, "")
        outputs.append(result)
        assert target.expert_dispatch == {"sort": 1, "pairs": 2}
        expected_petit = {("w1", tiles[0]): 1, ("w2", tiles[1]): 1} if any(tiles) else {}
        assert target.petit_dispatch == expected_petit
    assert outputs[0].isfinite().all() and outputs[0].any()
    for output in outputs[1:]:
        assert torch.equal(outputs[0].view(torch.int16), output.view(torch.int16))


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
check_tiled_block()
