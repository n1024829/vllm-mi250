"""Offline Nano operand calibration. No model initialization or serving hooks."""

import bisect
import math
import struct
from collections import Counter

# Positive finite E4M3FN codes, including subnormals and exponent 15.
GRID = tuple(math.ldexp(8 + (i % 8), i // 8 - 10) if i >= 8 else i / 512 for i in range(127))


def encode(x):
    if not math.isfinite(x):
        raise ValueError("Nonfinite operand")
    a = abs(x)
    i = min(126, bisect.bisect_left(GRID, a))
    if i and (a < GRID[i]):
        half = (GRID[i - 1] + GRID[i]) / 2
        if a < half or (a == half and i % 2):
            i -= 1
    return i | (128 if math.copysign(1, x) < 0 else 0)


def group(values, *, local=False, cache=False):
    """Return scale and bytes. Local activation/cache zero is a sentinel, not UE8M0 byte 0."""
    if len(values) != (128 if cache else 32):
        raise ValueError("Incomplete group")
    peak = max(map(abs, values))
    if not math.isfinite(peak):
        raise ValueError("Nonfinite peak")
    if cache and cache == "index":
        peak = max(peak, 1e-10)
    exponent = -126 if local else -127
    if peak:
        exponent = max(exponent, math.frexp(peak)[1] - 9)
        if peak > math.ldexp(448, exponent):
            exponent += 1
    if exponent > 127:
        raise ValueError("Outside scale range")
    scale = 0.0 if local and not peak else math.ldexp(1.0, exponent)
    return scale, [encode(x / (scale or 1.0)) for x in values]


def decode(scale, codes):
    return [math.copysign(GRID[i & 127] * scale, -1 if i & 128 else 1) for i in codes]


def vectors():
    # Fix scale one at all adjacent midpoints. Independently sweep every BF16
    # exponent just below, at and above the 448 threshold.
    yield [-0.0, 0.0] * 16
    for a, b in zip(GRID, GRID[1:]):
        mid = (a + b) / 2
        yield [448.0, -448.0, a, b, mid, -mid, -0.0, 0.0] * 4
    for e in range(-126, 128):
        for m in (223, 224, 225):
            x = math.ldexp(m, e - 7)
            yield [x, -x, x / 2, -x / 4] * 8
    for x in (2.0**-133, 2.0**-126, math.ldexp(255, 120)):
        yield [x, -x] * 16


def sensitivity():
    """FP32 products and striped reductions on fixed, exactly representable weights."""
    import random

    def single(x):
        return struct.unpack("f", struct.pack("f", x))[0]

    def dot(x, w, lanes):
        sums = [0.0] * lanes
        for i, (a, b) in enumerate(zip(x, w, strict=True)):
            sums[i % lanes] = single(sums[i % lanes] + single(a * b))
        while len(sums) > 1:
            sums = [single(a + b) for a, b in zip(sums[::2], sums[1::2])]
        return sums[0]

    rng = random.Random(401)
    for k in (768, 4096, 3072):
        x = [math.ldexp(rng.randrange(-255, 256), rng.randrange(-14, -6)) for _ in range(k)]
        w = [math.ldexp(rng.choice((-6, -3, -1, 0, 1, 3, 6)), rng.randrange(-12, 1)) for _ in x]
        mx = [a for i in range(0, k, 32) for a in decode(*group(x[i : i + 32]))]
        yield k, {name: [dot(v, w, n) for n in (1, 8, 32, 128)] for name, v in (("mx", mx), ("bf16", x))}


def check_cache(x, device):
    import torch

    from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu

    rows = []
    for width, kind in ((128, "index"), (512, "kv")):
        v = x[: 16 * width].reshape(16, width)
        expected = []
        for row in v.tolist():
            parts = [group(row[i : i + 128], local=True, cache=kind) for i in range(0, width, 128)]
            expected.append(
                [b for _, codes in parts for b in codes] + [b for s, _ in parts for b in struct.pack("<f", s)]
            )
        want = torch.tensor(expected, dtype=torch.uint8)
        torch.testing.assert_close(cpu.fp8_rows(v), want)
        rows.append((v.to(device), want))
    if device == "cuda":
        from vllm_cdna2.models.mistral5_nano.ops import store_rows

        (key, a), (kv, b) = rows
        page = torch.empty(16 * 660, dtype=torch.uint8, device=device)
        store_rows[(16,)](page, torch.arange(16, device=device), key, kv, page.numel(), P=16, DRAFT=False)
        torch.testing.assert_close(
            page.cpu(), torch.cat([a[:, :128].flatten(), a[:, 128:].flatten(), b.flatten()])
        )


def dispatch_probe(flat):
    """Observe actual projector inputs without allocating model weights."""
    import torch

    from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
    from vllm_cdna2.models.mistral5 import mistral5_launch as launch
    from vllm_cdna2.models.mistral5.mistral5_fast import activation_table

    seen = []

    def tap(x, w, s, ids, out, mode, **kw):
        raw = inputs[len(seen)]
        want = raw if mode == "bf16" else cpu.mx_input(raw)
        torch.testing.assert_close(x.cpu().view(torch.int16), want.view(torch.int16))
        seen.append((mode, kw.get("repeat", 1)))
        if mode == "packed" and kw.get("repeat", 1) == 10:
            out.copy_(hidden)
        else:
            out.zero_()

    dense = flat[:3072].reshape(1, -1)
    shared = flat[:4096].reshape(1, -1)
    up = flat[:768].reshape(1, -1)
    hidden = flat.repeat(2)[:40960].reshape(10, 4096)
    inputs = [
        dense,
        dense,
        cpu.activate(shared, 16.0, routed=False),
        up,
        cpu.activate(hidden, 16.0, routed=True),
    ]
    for mode, x in zip(("bf16", "trunc_signed", "lookup"), (dense, dense, shared)):
        buf = x.cuda()
        launch.linear(
            buf,
            None,
            None,
            torch.empty_like(buf),
            mode,
            scratch=torch.empty_like(buf),
            activation=activation_table(routed=False).cuda() if x is shared else None,
            projector=tap,
        )
    x = up.cuda()
    scratch = [
        torch.empty(shape, dtype=cpu.BF, device="cuda")
        for shape in ((1, 768), (10, 4096), (10, 4096), (10, 768))
    ]
    launch.expert_block(
        x,
        torch.arange(10, device="cuda")[None, :],
        torch.ones(1, 10, device="cuda"),
        (torch.empty(10, 4096, 0), None),
        (torch.empty(10, 768, 0), None),
        activation_table(routed=True).cuda(),
        scratch,
        torch.empty_like(x),
        projector=tap,
    )
    if seen != [("bf16", 1), ("trunc_signed", 1), ("lookup", 1), ("packed", 10), ("packed", 1)]:
        raise ValueError("Incomplete dispatch")
    print("projector inputs", seen)


def screen(device):
    import torch

    from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
    from vllm_cdna2.models.mistral5.mistral5_fast import activation_table

    if device == "cuda":
        from vllm_cdna2.models.mistral5 import mistral5_launch as launch

        if torch.cuda.device_count() != 1 or "MI210" not in torch.cuda.get_device_name():
            raise RuntimeError("Expected one MI210")
    flat = torch.tensor(list(vectors()), dtype=cpu.BF).flatten()
    check_cache(flat, device)
    counts = Counter()
    for vals in flat.view(-1, 32).tolist():
        a, b = group(vals), group(vals, local=True)
        counts["groups"] += 1
        counts["scale"] += a[0] != b[0]
        counts["codes"] += sum(x != y for x, y in zip(a[1], b[1]))
        counts["values"] += sum(x != y for x, y in zip(decode(*a), decode(*b)))
    print("local vs UE8M0", dict(counts), flush=True)
    for site, width, routed in (
        ("dense", 3072, None),
        ("shared", 4096, False),
        ("W1", 768, None),
        ("W2", 4096, True),
    ):
        x = flat.repeat(2)[: math.ceil(len(flat) / width) * width].reshape(-1, width)
        raw = x if routed is None else cpu.activate(x, 16.0, routed=routed)
        parts = [group(row, local=True) for row in raw.view(-1, 32).tolist()]
        codes, scales = cpu.fp8_groups(raw)
        torch.testing.assert_close(
            codes.view(torch.uint8).flatten(),
            torch.tensor([i for _, q in parts for i in q], dtype=torch.uint8),
        )
        torch.testing.assert_close(scales.flatten(), torch.tensor([s for s, _ in parts]), rtol=0, atol=0)
        expected = (
            torch.tensor([v for p in parts for v in decode(*p)], dtype=torch.float64)
            .to(cpu.BF)
            .reshape_as(raw)
        )

        def compare(y):
            torch.testing.assert_close(y.cpu().view(torch.int16), expected.view(torch.int16))

        compare(cpu.mx_input(raw))
        print(site, tuple(x.shape), "nonfinite reconstruction", int((~expected.isfinite()).sum()), flush=True)
        if device == "cuda":
            source = x.cuda()
            table = activation_table(routed=bool(routed)).cuda()
            out = torch.full_like(source, float("nan"))
            launch.prepare(source, table, out, activate=routed is not None)
            compare(out)
            out.fill_(float("nan"))
            launch.prepare(source, table, out, activate=routed is not None)
            compare(out)
    if device == "cuda":
        dispatch_probe(flat)
    print("sensitivity", list(sensitivity()))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    screen(parser.parse_args().device)
