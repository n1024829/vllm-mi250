"""Triton CPU interpreter checks for M2.49 streaming and M2.59 grouping."""

import os
from collections import Counter
from unittest.mock import patch

import torch

from vllm_cdna2.models.mistral5 import mistral5_fast as fast
from vllm_cdna2.models.mistral5_nano import mxfp4_probe as probe
from vllm_cdna2.models.mistral5_nano.candidate import Ordered
from vllm_cdna2.models.mistral5_nano.ordered_mx import projector


def route_ids(rows, pattern):
    ten = torch.arange(10, dtype=torch.int32)
    if pattern == "recorded":
        return torch.stack([ten.roll(i) for i in range(rows)])
    if pattern == "skewed":
        return torch.stack([torch.cat((ten[:5], 5 + (ten[5:] + 5 * i) % 165)) for i in range(rows)])
    if pattern == "disjoint":
        return torch.arange(rows * 10, dtype=torch.int32).reshape(rows, 10) * 17 % 170
    raise ValueError(pattern)


def check_decode():
    raw = torch.arange(256, dtype=torch.uint8).repeat(16).reshape(64, 64).contiguous()
    scales = torch.empty((64, 4), dtype=torch.uint8)
    for row in range(64):
        for group in range(4):
            scales[row, group] = (row * 4 + group) % 256
    raw_i32 = raw.to(torch.int32)
    assert torch.unique(torch.stack((raw_i32 & 15, raw_i32 >> 4), dim=-1)).numel() == 16
    assert torch.unique(scales.to(torch.int32)).numel() == 256
    out32 = probe.decode_words(raw, scales, 32)
    out128 = probe.decode_words(raw, scales, 128)
    assert torch.equal(out32.view(torch.int16), out128.view(torch.int16))
    safe = torch.where(scales == 255, torch.tensor(127, dtype=torch.uint8), scales)
    oracle = fast._decode_pairs(raw, safe)
    non255 = (scales != 255).repeat_interleave(32, dim=1)
    assert torch.equal(out128[non255].view(torch.int16), oracle[non255].view(torch.int16))
    assert bool(out128[~non255].isnan().all())
    words = out128.view(torch.int16).to(torch.int32) & 0xFFFF
    mask = torch.logical_and((words & 0x7F80) == 0, (words & 0x007F) != 0)
    assert int(mask.to(torch.int32).sum()) > 0
    tail_raw = torch.arange(80, dtype=torch.uint8).reshape(1, 80).expand(16, 80).contiguous()
    tail_scales = (
        torch.tensor([0, 1, 2, 127, 254], dtype=torch.uint8).reshape(1, 5).expand(16, 5).contiguous()
    )
    tail = probe.decode_words(tail_raw, tail_scales, 32)
    assert torch.equal(tail.view(torch.int16), fast._decode_pairs(tail_raw, tail_scales).view(torch.int16))


def make_bank(k, n, seed, scales_lo=118, scales_hi=126):
    gen = torch.Generator().manual_seed(seed)
    raw = torch.randint(0, 256, (512, n, k // 2), dtype=torch.uint8, generator=gen)
    scales = torch.randint(scales_lo, scales_hi, (512, n, k // 32), dtype=torch.uint8, generator=gen)
    return raw, scales


def make_target(stream, groups):
    target = object.__new__(Ordered)
    target.expert_reuse = False
    target.expert_dispatch = Counter()
    target.expert_stream = stream
    target.expert_groups = groups
    target.project = projector(
        experts=True,
        panels=True,
        four=True,
        max_rows=512,
        expert_dispatch=target.expert_dispatch,
        stream=stream,
        groups=groups,
    )
    return target


def run_projection(data, *, stream, groups):
    raw, scales, ids, x, repeat, n = data
    rows, k = len(ids), x.shape[1]
    target = make_target(stream, groups)
    routes = target.expert_routes(ids) if groups else None
    out = torch.full((rows * 10, n), float("nan"), dtype=torch.bfloat16)
    with patch.object(torch.Tensor, "is_cuda", True):
        target.project(x, raw, scales, ids, out, "packed", repeat=repeat, routing=routes)
    expected_counts = {}
    if groups and rows > 1:
        expected_counts["sort"] = 1
        expected_counts["groups"] = 1
    elif stream and rows == 1 and n % 16 == 0 and k % 128 == 0:
        expected_counts["stream"] = 1
    else:
        expected_counts["tile16"] = 1
    assert target.expert_dispatch == expected_counts, (target.expert_dispatch, expected_counts)
    assert torch.isfinite(out).all() and out.any()
    return out


def parity(data, *, stream=False, groups=False):
    off = run_projection(data, stream=False, groups=False)
    on = run_projection(data, stream=stream, groups=groups)
    assert torch.equal(off.view(torch.int16), on.view(torch.int16))
    return off, data[2].clone()


def check_stream_full():
    for k, n, repeat in ((768, 16, 10), (4096, 16, 1)):
        raw, scales = make_bank(k, n, 249 + k)
        ids = torch.tensor([[3, 0, 7, 5, 1, 9, 2, 6, 4, 8]], dtype=torch.int32)
        x = torch.randn(1 if repeat == 10 else 10, k).bfloat16()
        parity((raw, scales, ids, x, repeat, n), stream=True)
    # Changed and restored routes through the actual projector dispatch.
    raw, scales = make_bank(128, 16, 263)
    ids = torch.tensor([[3, 0, 7, 5, 1, 9, 2, 6, 4, 8]], dtype=torch.int32)
    x = torch.randn(1, 128).bfloat16()
    data = (raw, scales, ids, x, 10, 16)
    reference, before = parity(data, stream=True)
    changed = torch.roll(ids, 1, dims=1)
    assert not torch.equal(changed, ids)
    changed_off, _ = parity((raw, scales, changed, x, 10, 16), stream=True)
    assert not torch.equal(reference.view(torch.int16), changed_off.view(torch.int16))
    restored, _ = parity(data, stream=True)
    assert torch.equal(reference.view(torch.int16), restored.view(torch.int16))
    assert torch.equal(ids, before)
    # Unsupported K falls back to tile16; multi-row streaming also falls back.
    raw, scales = make_bank(96, 32, 301)
    ids = torch.tensor([[1, 0, 2, 3, 4, 5, 6, 7, 8, 9]], dtype=torch.int32)
    x = torch.randn(1, 96).bfloat16()
    parity((raw, scales, ids, x, 10, 32), stream=True)
    raw, scales = make_bank(64, 32, 302)
    ids = torch.tensor([[1, 0, 2, 3, 4, 5, 6, 7, 8, 9], [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]], dtype=torch.int32)
    x = torch.randn(2, 64).bfloat16()
    parity((raw, scales, ids, x, 10, 32), stream=True)


def check_groups_small():
    for rows in (2, 3, 4, 17):
        for pattern in ("recorded", "skewed", "disjoint"):
            raw, scales = make_bank(64, 16, 317 + rows)
            ids = route_ids(rows, pattern)
            x = torch.randn(rows, 64).bfloat16()
            parity((raw, scales, ids, x, 10, 16), groups=True)
    for rows in (2, 3, 4):
        for pattern in ("recorded", "skewed"):
            raw, scales = make_bank(64, 16, 327 + rows)
            ids = route_ids(rows, pattern)
            x = torch.randn(rows * 10, 64).bfloat16()
            parity((raw, scales, ids, x, 1, 16), groups=True)
    for rows, pattern in ((2, "skewed"), (3, "recorded"), (4, "disjoint"), (17, "recorded")):
        raw, scales = make_bank(64, 16, 337 + rows)
        ids = route_ids(rows, pattern)
        x = torch.randn(rows, 64).bfloat16()
        data = (raw, scales, ids, x, 10, 16)
        reference, before = parity(data, groups=True)
        changed = torch.roll(ids, 1, dims=1)
        changed_off, _ = parity((raw, scales, changed, x, 10, 16), groups=True)
        assert not torch.equal(reference.view(torch.int16), changed_off.view(torch.int16))
        restored, _ = parity(data, groups=True)
        assert torch.equal(reference.view(torch.int16), restored.view(torch.int16))
        assert torch.equal(ids, before)


def check_groups_full_and_tails():
    for k, n, repeat in ((768, 16, 10), (4096, 16, 1)):
        raw, scales = make_bank(k, n, 331 + k)
        ids = route_ids(2, "recorded")
        x = torch.randn(2 if repeat == 10 else 20, k).bfloat16()
        parity((raw, scales, ids, x, repeat, n), groups=True)
    raw, scales = make_bank(32, 16, 353)
    ids = route_ids(504, "recorded")
    x = torch.randn(504, 32).bfloat16()
    parity((raw, scales, ids, x, 10, 16), groups=True)
    # Row 1 is the ordered control under group-only; both flags select stream.
    raw, scales = make_bank(128, 16, 359)
    ids = route_ids(1, "recorded")
    x = torch.randn(1, 128).bfloat16()
    parity((raw, scales, ids, x, 10, 16), groups=True)
    parity((raw, scales, ids, x, 10, 16), stream=True, groups=True)


def check_subnormals():
    rows = 3
    gen = torch.Generator().manual_seed(367)
    raw = torch.randint(0, 256, (512, 16, 128), dtype=torch.uint8, generator=gen)
    scales = torch.zeros((512, 16, 8), dtype=torch.uint8)
    scales[:, :, 1::2] = 1
    x = (torch.randn(rows, 256, generator=gen) * (2.0**80)).bfloat16()
    data = (raw, scales, route_ids(rows, "recorded"), x, 10, 16)
    reference, _ = parity(data, groups=True)
    assert torch.isfinite(reference).all() and reference.any()
    stream_data = (raw, scales, route_ids(1, "recorded"), x[:1], 10, 16)
    reference, _ = parity(stream_data, stream=True)
    assert torch.isfinite(reference).all() and reference.any()


def main():
    assert os.environ.get("TRITON_INTERPRET") == "1"
    torch.manual_seed(251)
    check_decode()
    print("decode ok", flush=True)
    check_stream_full()
    print("stream ok", flush=True)
    check_groups_small()
    print("groups small ok", flush=True)
    check_groups_full_and_tails()
    print("groups full/tails ok", flush=True)
    check_subnormals()
    print("subnormals ok", flush=True)


if __name__ == "__main__":
    main()
