"""M2.5 synthetic 256/257 peer isolation. No checkpoint or server required."""

import argparse
import os
from pathlib import Path

CASES = ("A", "B", "AB", "BA")


def same(label, actual, expected):
    import torch

    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise ValueError(f"{label} shape or dtype")
    a, b = actual.cpu().contiguous(), expected.cpu().contiguous()
    if not torch.isfinite(a).all() or not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
        raise ValueError(f"{label} mismatch")


def fixture(order):
    """Nine new tokens per request. Reverse both scheduling and page placement."""
    import torch

    from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
    from vllm_cdna2.models.mistral5_nano import sparse

    if order not in CASES:
        raise ValueError("Unexpected request order")
    pages = sparse.Paged(torch.full((5, 256, 660), 255, dtype=torch.uint8), False)
    table, requests, ends, slots, queries, keys, values, histories = [], [], [], [], [], [], [], []
    for i, name in enumerate(order):
        gen = torch.Generator().manual_seed(256 + int(name == "B"))
        length = 256 if name == "A" else 257
        prefix = length - 9
        table.append([4 - 2 * i, 3 - 2 * i if length > 256 else -1])
        key = torch.randn(length, 128, generator=gen).bfloat16()
        kv = torch.randn(length, 512, generator=gen).bfloat16()
        q = torch.randn(9, 16, 256, generator=gen).bfloat16()
        codes = cpu.fp8_rows(key[:prefix])
        page = table[-1][0]
        pages.keys[page, :prefix] = codes[:, :128]
        pages.scales[page, :prefix] = codes[:, 128:].contiguous().view(torch.float32).flatten()
        packed = cpu.fp8_rows(kv)
        pages.kv[page, :prefix] = packed[:prefix]
        logical = cpu.unpack_rows(packed)
        for pos in range(prefix, length):
            requests.append(i)
            ends.append(pos + 1)
            slots.append(table[-1][pos // 256] * 256 + pos % 256)
            queries.append(q[pos - prefix])
            keys.append(key[pos])
            values.append(kv[pos])
            histories.append(logical[: pos + 1])

    # Keep isolated calls eligible for the actual >16-row prefill dispatch.
    pad = max(1, 17 - len(ends))
    maximum = max(ends)
    batch = sparse.Batch(
        torch.tensor(table, dtype=torch.int32),
        torch.tensor(slots + [-1] * pad),
        torch.tensor(requests + [-1] * pad, dtype=torch.int32),
        torch.tensor(ends + [0] * pad, dtype=torch.int32),
        maximum,
    )

    def padded(items):
        return torch.stack(items + [torch.zeros_like(items[0])] * pad)

    return pages, batch, padded(queries), padded(keys), padded(values), histories


def products(q, rows, lengths, width):
    """Independent CPU dot orders. Keep the serial and two-sum witnesses."""
    import torch

    from vllm_cdna2.models.mistral5_nano.ordered_sigmoid import vector_softmax

    live = torch.arange(width)[None, :] < lengths[:, None]
    valid = live[:, None, :]
    key, value = rows.chunk(2, dim=-1)
    heads = torch.arange(16)[None, :, None]

    def ordered(a, b, columns, stop):
        n, _, k = a.shape
        full = columns[:, None, None] // 8 * 8
        col = torch.arange(b.size(2))[None, None, :]
        edge = ((heads < 6) & (col < 8)) | ((heads // 6 == full // 8 % 2) & (col >= full - 8))
        paired = ((heads >= 12) | edge) & (col < full) & (lengths[:, None, None] <= 256)
        serial = torch.zeros(n, 16, b.size(2))
        even, odd = serial.clone(), serial.clone()
        for j in range(k):
            # FP64 holds each product of the FP32 weight and scaled FP8 value.
            term = a[:, :, j, None].double() * b[:, None, j].double()
            serial = (serial.double() + term).float()
            if j % 2:
                separate = (stop > j)[:, None, None]
                odd = torch.where(separate, (odd.double() + term).float(), odd)
                even = torch.where(separate, even, (even.double() + term).float())
            else:
                even = (even.double() + term).float()
        return torch.where(paired, even + odd, serial), serial, even + odd

    scores, serial, pair = ordered(q, key.transpose(1, 2), lengths, torch.full_like(lengths, 256))
    scores = (scores / 16).masked_fill(~valid, 0)
    mask = live.clone()
    mask[:, 0] |= lengths == 0
    prob = vector_softmax(scores, mask)
    mix, serial_mix, pair_mix = ordered(prob, value, torch.full_like(lengths, 256), lengths // 8 * 8)
    for length in (256, 257):
        index = lengths == length
        if index.any() and not (serial[index, :, :8] != pair[index, :, :8]).any():
            raise ValueError("Insensitive score fixture")
        if index.any() and not (serial_mix[index, :, :8] != pair_mix[index, :, :8]).any():
            raise ValueError("Insensitive value fixture")
    return scores, mask, prob, mix


def routes(y, device=False):
    import torch

    from vllm_cdna2.models.mistral5_nano.ordered_router import ordered_route

    # An identity panel feeds actual attention outputs into a synthetic router.
    x = y.flatten(1)[:, :3072].contiguous()
    if device:
        from vllm_cdna2.models.mistral5_nano.ordered_panel import router_logits

        logits = router_logits(x, torch.eye(512, 3072, device=x.device, dtype=x.dtype))
    else:
        logits = x[:, :512].float()
    bias = logits.new_zeros(512)
    bias[-1] = 0.25
    gains, ids = ordered_route(logits, bias, vector_exp=True)
    return logits, gains, ids


def reference(order, stream=None):
    import torch

    from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
    from vllm_cdna2.models.mistral5_nano import candidate

    pages, batch, q, key, kv, histories = fixture(order)
    width = 256 if batch.maximum == 256 else 512
    pages.write(batch, key, kv)
    ids = pages.select(batch, q.new_zeros(len(q), 4, 128), q.new_zeros(len(q), 4))
    blocks, offsets, pad, live = candidate.locations(pages, batch, ids, 0, width, packed=True)
    rows = torch.zeros(len(q), width, 512)
    for i, history in enumerate(histories):
        rows[i, : len(history)] = history
    decoded = cpu.unpack_rows(pages.kv[blocks[live], offsets[live]])
    same("logical history", decoded, torch.cat(histories))
    scores, mask, prob, mix = products(q, rows, batch.ends, width)
    live[:, 0] |= pad
    same("causal mask", live, mask)
    if not torch.isfinite(prob).all() or prob.masked_select(~mask[:, None, :]).any() or mix[pad].any():
        raise ValueError("Nonzero padding")
    y = mix.bfloat16()
    logits, gains, route_ids = routes(y)
    if route_ids[-1].tolist() != [511, *range(9)]:
        raise ValueError("Router tie order")
    if stream is not None:
        # The HIP reader consumes fixed little-endian records in CASES order.
        stale = torch.arange(width)[None, :] >= batch.ends[:, None]
        poisoned = rows.masked_fill(stale[:, :, None], torch.nan)
        for tensor in (batch.ends, q.float(), poisoned, scores, prob, mix):
            tensor.contiguous().numpy().tofile(stream)
    return dict(
        scores=scores,
        mask=mask,
        prob=prob,
        output=y,
        cache=pages.cache,
        logits=logits,
        gains=gains,
        ids=route_ids,
    )


def check_device(order, expected, enabled):
    from unittest.mock import patch

    import torch

    from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
    from vllm_cdna2.models.mistral5_nano import candidate, ordered_sigmoid, prefill_attention, sparse

    initial, batch, q, key, kv, _ = fixture(order)
    pages = sparse.Paged(initial.cache.cuda(), False)
    m = sparse.Batch(
        *(x.cuda() for x in (batch.table, batch.slots, batch.requests, batch.ends)), batch.maximum
    )
    op = object.__new__(candidate.Ordered)
    op.prefill, op.prefill_count = enabled, 0
    op.prefill_kernel = "off"
    op.lut = torch.arange(256, dtype=torch.uint8).view(cpu.FP8).float().cuda()
    original = ordered_sigmoid.vector_softmax
    captured = []

    def observe(scores, mask):
        p = original(scores, mask)
        captured.append((scores.clone(), mask.clone(), p.clone()))
        return p

    q = q.cuda()
    with patch.object(prefill_attention if enabled else ordered_sigmoid, "vector_softmax", observe):
        y = op.attend(pages, m, q, kv.cuda(), q.new_zeros(len(q), 4, 128), key.cuda(), q.new_zeros(len(q), 4))
    if op.prefill_count != int(enabled) or len(captured) != (1 if enabled else 3):
        raise ValueError("Missing attention dispatch")
    scores, mask, prob = (torch.cat(parts) for parts in zip(*captured, strict=True))
    logits, gains, ids = routes(y, device=True)
    observed = dict(
        scores=scores.masked_fill(~mask[:, None, :], 0),
        mask=mask,
        prob=prob,
        output=y,
        cache=pages.cache,
        logits=logits,
        gains=gains,
        ids=ids,
    )
    for label, value in observed.items():
        same(f"{order} prefill={enabled} {label}", value, expected[label])


def _length_pages(length, generator, *, zero_keys=False):
    import torch

    from vllm_cdna2.models.mistral5_nano import sparse

    p = 256
    blocks = (length + p - 1) // p
    pages = sparse.Paged(torch.zeros(blocks + 1, p, sparse.page_bytes(False), dtype=torch.uint8), False)
    table = torch.tensor([list(range(blocks, 0, -1))], dtype=torch.int32)
    pos = torch.arange(length)
    slots = table[0, pos // p].long() * p + pos % p
    full = sparse.Batch(
        table,
        slots,
        torch.zeros(length, dtype=torch.int32),
        torch.arange(1, length + 1, dtype=torch.int32),
        length,
    )
    if zero_keys:
        key = torch.zeros(length, 128, dtype=torch.bfloat16)
    else:
        key = torch.randn(length, 128, generator=generator).bfloat16()
    kv = torch.randn(length, 512, generator=generator).bfloat16()
    pages.write(full, key, kv)
    return pages, table, pos, slots, key, kv


def _check_row(pages, table, positions, kv):
    import torch

    from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu

    index = torch.tensor(positions, dtype=torch.long)
    got = pages.kv[table[0, index // pages.p].long(), index % pages.p]
    expected = cpu.fp8_rows(kv[index])
    same("targeted cache", got, expected)


def length_boundaries():
    """Targeted 511/512/513 page, live-key, mask and 513-tail checks."""
    import torch

    from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
    from vllm_cdna2.models.mistral5_nano import candidate, sparse

    for length in (511, 512, 513):
        gen = torch.Generator().manual_seed(500 + length)
        pages, table, pos, slots, key, kv = _length_pages(length, gen)
        full = sparse.Batch(
            table,
            slots,
            torch.zeros(length, dtype=torch.int32),
            torch.arange(1, length + 1, dtype=torch.int32),
            length,
        )
        decoded = cpu.unpack_rows(pages.kv[table[0, pos // pages.p].long(), pos % pages.p])
        source = cpu.unpack_rows(cpu.fp8_rows(kv))
        same(f"{length} cache", decoded, source)
        pages.check(full)
        m = sparse.Batch(
            table,
            slots[-1:].clone(),
            torch.zeros(1, dtype=torch.int32),
            torch.tensor([length], dtype=torch.int32),
            length,
        )
        iq = torch.randn(1, 4, 128, generator=gen).bfloat16()
        weights = torch.randn(1, 4, generator=gen).bfloat16()
        ids = pages.select(m, iq, weights)
        if ids[0, :length].tolist() != list(range(length)) or (ids[0, length:] != -1).any():
            raise ValueError(f"{length} selection order")
        count = min(sparse.TOP, 1 << (max(16, length) - 1).bit_length())
        blocks, offsets, pad, live = candidate.locations(pages, m, ids, 0, count, packed=True)
        expected_blocks = table[0, pos // pages.p].long()[None]
        expected_offsets = (pos % pages.p).long()[None]
        if (
            pad.any()
            or not live[0, :length].all()
            or live[0, length:].any()
            or not torch.equal(blocks[0, :length], expected_blocks[0])
            or not torch.equal(offsets[0, :length], expected_offsets[0])
        ):
            raise ValueError(f"{length} causal mask or location order")
        if length == 513:
            # The single-row tail after a 512-row chunk still sees all live keys.
            q = torch.randn(1, 16, 256, generator=gen).bfloat16()
            y, selected = pages.forward(m, q, kv[-1:], iq, key[-1:], weights)
            live = selected[0][selected[0] >= 0].long()
            rows = pages.kv[table[0, live // pages.p].long(), live % pages.p]
            k, v = cpu.unpack_rows(rows).chunk(2, -1)
            ref = (q[0].float() @ k.T / 16).softmax(-1) @ v
            same("513 tail attention", y[0], ref.to(cpu.BF))
        _check_row(pages, table, sorted({0, 1, 255, 256, length - 1}), kv)
    return (511, 512, 513)


def sparse_length_boundaries():
    """Targeted 2048/2049 selection, ties, live mask, cache and one-row outputs."""
    import torch

    from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
    from vllm_cdna2.models.mistral5_nano import candidate, sparse

    for length in (2048, 2049):
        gen = torch.Generator().manual_seed(2000 + length)
        pages, table, pos, slots, key, kv = _length_pages(length, gen, zero_keys=True)
        if length > sparse.TOP:
            block = table[0, 2048 // pages.p].long()
            offset = 2048 % pages.p
            pages.keys[block, offset].fill_(56)
            pages.scales[block, offset] = 1.0
        m = sparse.Batch(
            table,
            slots[-1:].clone(),
            torch.zeros(1, dtype=torch.int32),
            torch.tensor([length], dtype=torch.int32),
            length,
        )
        iq = torch.ones(1, 4, 128, dtype=torch.bfloat16)
        weights = torch.ones(1, 4, dtype=torch.bfloat16)
        ids = pages.select(m, iq, weights)
        if length == 2048:
            expected = list(range(2048))
        else:
            # Position 2048 wins; the earliest tied chronological positions
            # fill the remaining shortlist positions and drop 2047.
            expected = [2048, *range(2047)]
        if ids[0].tolist() != expected:
            raise ValueError(f"{length} sparse selection or tie order")
        blocks, offsets, pad, live = candidate.locations(pages, m, ids, 0, sparse.TOP, packed=True)
        chosen = ids[0].long()
        if (
            pad.any()
            or not live.all()
            or not torch.equal(blocks[0], table[0, chosen // pages.p].long())
            or not torch.equal(offsets[0], chosen % pages.p)
        ):
            raise ValueError(f"{length} sparse live mask or locations")
        if length > sparse.TOP:
            bad = ids.clone()
            bad[0, -1] = length
            try:
                candidate.locations(pages, m, bad, 0, sparse.TOP, packed=True)
            except RuntimeError as exc:
                if "causal" not in str(exc):
                    raise
            else:
                raise ValueError(f"{length} accepted a future position")
        positions = [0, 1, 255, 256, 511, 512, 2047] + ([2048] if length > sparse.TOP else [])
        _check_row(pages, table, positions, kv)
        # One zero-mean query with a deterministic positive last key checks the
        # sparse mix against an independent CPU reference. Keep it to one row.
        q = torch.randn(1, 16, 256, generator=gen).bfloat16()
        key_last = torch.ones(1, 128, dtype=torch.bfloat16) if length > sparse.TOP else key[-1:]
        if length > sparse.TOP:
            # Preserve the deliberately high last index key while the value
            # row is written again by Paged.forward.
            last_block, last_offset = table[0, 2048 // pages.p].long(), 2048 % pages.p
            pages.keys[last_block, last_offset].fill_(56)
            pages.scales[last_block, last_offset] = 1.0
        iq = torch.ones(1, 4, 128, dtype=torch.bfloat16)
        weights = torch.ones(1, 4, dtype=torch.bfloat16)
        y, selected = pages.forward(m, q, kv[-1:], iq, key_last, weights)
        if length > sparse.TOP and selected[0, 0].item() != 2048:
            # Writing the last key must not remove the late winner.
            raise ValueError("2049 forward lost late selection")
        live_ids = selected[0][selected[0] >= 0].long()
        rows = pages.kv[table[0, live_ids // pages.p].long(), live_ids % pages.p]
        k, v = cpu.unpack_rows(rows).chunk(2, -1)
        ref = (q[0].float() @ k.T / 16).softmax(-1) @ v
        same(f"{length} sparse attention", y[0], ref.to(cpu.BF))
    return (2048, 2049)


def run_lengths():
    return dict(
        lengths=length_boundaries(),
        sparse=sparse_length_boundaries(),
    )


def run(device=False, stream=None):
    import torch

    if device:
        from vllm_cdna2.plugin import capability

        devices = capability(torch)
        if len(devices) != 1 or not devices[0]["supported"] or os.getenv("TRITON_INTERPRET", "0") != "0":
            raise ValueError("Expose one gfx90a die with native Triton")
        import triton

        from vllm_cdna2.runtime import site_hash

        print(devices, torch.__version__, triton.__version__, site_hash(), flush=True)
    isolated = {}
    for order in CASES:
        expected = reference(order, stream)
        for i, name in enumerate(order):
            width = 256 if name == "A" else 512
            for label, tensor in expected.items():
                if label == "cache":
                    continue
                part = tensor[i * 9 : (i + 1) * 9]
                if label in ("scores", "mask", "prob"):
                    part = part[..., :width]
                if len(order) == 1:
                    isolated[name, label] = part
                else:
                    same(f"{order} peer {label}", part, isolated[name, label])
        if device:
            for enabled in (False, True, True, False):
                check_device(order, expected, enabled)
                print(order, "prefill", int(enabled), "matched", flush=True)
        print(order, "passed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--gfx90a", action="store_true")
    mode.add_argument("--export", type=Path)
    args = parser.parse_args()
    import torch

    torch.set_num_threads(2)
    if args.export:
        with args.export.open("xb") as stream:
            run(stream=stream)
    else:
        run(device=args.gfx90a)


if __name__ == "__main__":
    main()
