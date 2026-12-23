"""Shared Nano MXFP4 arithmetic fixtures, routes and output schema.

M2.27 (INT8) and M2.28 (FP16) use these identical banks, inputs and routes.
The harness is arithmetic-agnostic: tests pass each candidate's reference
projection and receive the same output fields for comparison.
"""

from math import ceil

import torch

FIELDS = ("w1", "w2", "combined", "dispatch")
TOP = 10
SEED = 223
REAL_SCALE_ATOL = 5e-4
REAL_SCALE_RTOL = 2**-7


def alignment(tokens, experts, block=16):
    """Deterministic changed routes and their 16-row expert alignment."""
    # Ten distinct IDs per token, with repeated experts and reversed slot order
    # across tokens. Every fixture keeps the same routes for both paths.
    first = [3, 0, 7, 5, 1, 9, 2, 11, 4, 6]
    second = [14, 6, 12, 2, 15, 9, 8, 0, 10, 5]
    if experts < 16:
        first = [i % experts for i in first]
        second = [i % experts for i in second]
    rows = [first, second] if tokens > 1 else [first]
    ids = torch.tensor([rows[i % len(rows)] for i in range(tokens)], dtype=torch.int32)
    return ids, align(ids, experts)


def align(ids, experts, block=16):
    """Align flattened route IDs into 16-row owner blocks."""
    values = ids.flatten().tolist()
    groups = {}
    for slot, expert in enumerate(values):
        if not 0 <= expert < experts:
            raise ValueError("Route outside the local expert bank")
        groups.setdefault(expert, []).append(slot)
    slots, owners = [], []
    sentinel = len(values)
    for expert, members in sorted(groups.items()):
        members = list(members)
        members.extend([sentinel] * (-len(members) % block))
        slots.extend(members)
        owners.extend([expert] * (len(members) // block))
    return (
        torch.tensor(slots, dtype=torch.int32),
        torch.tensor(owners, dtype=torch.int32),
        torch.tensor([len(slots)], dtype=torch.int32),
    )


def _dyadic(rows, cols, shift=4):
    index = torch.arange(rows * cols, dtype=torch.int64)
    return (((index * 5) % 17) - 8).reshape(rows, cols).to(torch.float32).div(2**shift).bfloat16()


def fixture(seed=SEED, tokens=2, experts=16, w1=(4096, 768), w2=(768, 4096)):
    """Full-width W1/W2 shapes over a compact local expert slice.

    Every byte pair pattern is covered by the raw bank fixture; a constant
    E8M0 scale (127, i.e. 1.0) keeps the shared dyadic sums exact in FP32 so
    different legal reduction orders produce identical BF16 words.
    """
    if not tokens >= 1 or experts < 1:
        raise ValueError("Expected a nonempty fixture")
    n1, k1 = w1
    n2, k2 = w2
    if min(n1, n2, k1, k2) <= 0 or any(v % 32 for v in (n1, n2, k1, k2)):
        raise ValueError("Expected complete 32-value groups and output tiles")
    gen = torch.Generator().manual_seed(seed)

    def bank(n, k):
        raw = torch.randint(0, 256, (experts, n, k // 2), dtype=torch.uint8, generator=gen)
        raw[0, 0, :8] = torch.tensor([0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE], dtype=torch.uint8)
        scales = torch.full((experts, n, k // 32), 127, dtype=torch.uint8)
        return raw, scales

    up_raw, up_scale = bank(n1, k1)
    down_raw, down_scale = bank(n2, k2)
    ids, routing = alignment(tokens, experts)
    gains = (((torch.arange(tokens * TOP) * 7) % 13) + 1).float().reshape(tokens, TOP) / 16
    gains[:, 2] = 0.0
    return dict(
        seed=seed,
        id=f"nano-mxfp4-shared-seed{seed}-t{tokens}-e{experts}-w1-{n1}x{k1}-w2-{n2}x{k2}",
        tokens=tokens,
        experts=experts,
        ids=ids,
        routing=routing,
        gains=gains,
        x1=_dyadic(tokens, k1),
        x2=_dyadic(tokens * TOP, k2),
        x_block=_dyadic(tokens, k1),
        up=(up_raw, up_scale),
        down=(down_raw, down_scale),
    )


def scale_boundary_operands():
    """All E2M1 nibbles at the documented E8M0 code boundary values."""
    tests = []
    for scale in (0, 1, 2, 61, 124, 125, 126, 127, 128, 252, 253, 254, 255):
        raw = torch.tensor([[0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE] * 2], dtype=torch.uint8)
        scales = torch.tensor([[scale]], dtype=torch.uint8)
        tests.append((scale, raw, scales))
    return tests


def _ordered_reduce(values):
    """Match ordered_mx._expert_four's 4-lane, per-32-group FP32 order."""
    values = values.float()
    windows, cols, k = values.shape
    groups = k // 32
    sums = torch.zeros((windows, cols, 4), dtype=torch.float32)
    reshaped = values.reshape(windows, cols, groups, 8, 4)
    for group in range(groups):
        for chunk in range(8):
            sums = sums + reshaped[:, :, group, chunk, :]
    return sums[..., 0] + sums[..., 1] + sums[..., 2] + sums[..., 3]


def ordered_project_cpu(x, w, s, out, ids, routing, repeat):
    """CPU ordered-path projection reference using the common decoder."""
    from vllm_cdna2.models.mistral5 import mistral5_fast as fast

    del ids
    slots, owners, end = routing
    out_rows, n = out.shape
    out.zero_()
    end_value = int(end.item())
    cache = {}
    for block in range(end_value // 16):
        expert = int(owners[block].item())
        live = slots[block * 16 : (block + 1) * 16].tolist()
        active = [(slot, slot // repeat) for slot in live if 0 <= slot < out_rows]
        if not active:
            continue
        if expert not in cache:
            cache[expert] = fast._decode_pairs(w[expert], s[expert]).float()
        matrix = cache[expert]
        rows = torch.tensor([source for _, source in active], dtype=torch.long)
        dst = torch.tensor([slot for slot, _ in active], dtype=torch.long)
        vals = x[rows, None, :].float() * matrix[None, :, :]
        out[dst] = _ordered_reduce(vals).to(torch.bfloat16)


def prepare_cpu(x):
    from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu

    return cpu.mx_input(x)


def prepare_activation_cpu(y):
    from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu

    return cpu.mx_input(cpu.activate(y, 16.0, routed=True))


def combine_cpu(down, gains):
    rows, latent = gains.shape[0], down.shape[1]
    acc = torch.zeros((rows, latent), dtype=torch.float32)
    for i in range(TOP):
        slot = torch.arange(rows) * TOP + i
        gain = gains[:, i]
        value = down[slot].float()
        acc = acc + torch.where(gain[:, None] == 0.0, torch.zeros_like(value), value * gain[:, None])
    return acc.to(torch.bfloat16)


def compare_outputs(actual, expected, *, atol=0.0, rtol=0.0):
    """Compare shared output fields exactly, or within an absolute/relative bound.

    The default ``atol=rtol=0`` is the exact Mini-style contract used by
    synthetic fixtures. ``REAL_SCALE_ATOL`` and ``REAL_SCALE_RTOL`` define the
    documented real-scale envelope where the FP16 activation cast, FP32 scale
    association or hardware MFMA reduction order can round differently.
    Nonfinite positions always require bit equality, including NaN payloads.
    """
    if tuple(actual.keys()) != FIELDS or tuple(expected.keys()) != FIELDS:
        raise ValueError("Incomplete shared output fields")
    for field in FIELDS:
        a, b = actual[field], expected[field]
        if field == "dispatch":
            if a != b:
                raise ValueError(f"Dispatch mismatch: {a} != {b}")
            continue
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError(f"Mismatched {field} output shape or dtype")
        bits_equal = a.view(torch.int16) == b.view(torch.int16)
        if bool(bits_equal.all()):
            continue
        finite = torch.isfinite(a) & torch.isfinite(b)
        nonfinite = ~finite
        if nonfinite.any() and not bool(bits_equal[nonfinite].all()):
            index = int((nonfinite & ~bits_equal).flatten().nonzero()[0])
            raise ValueError(
                f"Nonfinite mismatch in {field}: index {index}, "
                f"expected {b.flatten()[index].item()}, got {a.flatten()[index].item()}"
            )
        if (atol > 0 or rtol > 0) and finite.any():
            diff = (a.float() - b.float()).abs()
            bound = atol + rtol * b.float().abs()
            ratio = torch.where(finite, diff / bound, torch.zeros_like(diff))
            worst = int(ratio.argmax())
            if float(ratio.flatten()[worst]) <= 1.0:
                continue
            mismatched = int((finite & (diff > bound)).sum())
            raise ValueError(
                f"{field} exceeds the finite rounding bound: {mismatched} words, "
                f"worst index {worst}, expected {b.flatten()[worst].item()}, "
                f"got {a.flatten()[worst].item()}, bound ratio {float(ratio.flatten()[worst]):.6g}"
            )
        mismatched = int((~bits_equal).sum())
        if torch.isfinite(b).all() and torch.isfinite(a).all():
            diff = (a.float() - b.float()).abs()
            worst = int(diff.argmax())
            raise ValueError(
                f"Bit mismatch in {field}: {mismatched} words, worst index {worst}, "
                f"expected {b.flatten()[worst].item()}, got {a.flatten()[worst].item()}"
            )
        raise ValueError(f"Nonfinite or mismatched {field} output")


def run_cpu_block(project_cpu, data):
    """Evaluate W1, W2 and the combined expert block on the shared fixture."""
    up_raw, up_scale = data["up"]
    down_raw, down_scale = data["down"]
    ids, routing = data["ids"], data["routing"]
    tokens = data["tokens"]
    x1, x2 = data["x1"], data["x2"]
    calls = []

    def project(x, w, s, out, ids, routing, repeat):
        project_cpu(x, w, s, out, ids, routing, repeat)
        calls.append(repeat)

    w1 = torch.empty((tokens * TOP, up_raw.shape[1]), dtype=torch.bfloat16)
    project(x1, up_raw, up_scale, w1, ids, routing, 10)
    w2 = torch.empty((tokens * TOP, down_raw.shape[1]), dtype=torch.bfloat16)
    project(x2, down_raw, down_scale, w2, ids, routing, 1)
    a = prepare_cpu(data["x_block"])
    y1 = torch.empty_like(w1)
    project(a, up_raw, up_scale, y1, ids, routing, 10)
    hidden = prepare_activation_cpu(y1)
    y2 = torch.empty_like(w2)
    project(hidden, down_raw, down_scale, y2, ids, routing, 1)
    combined = combine_cpu(y2, data["gains"])
    return dict(w1=w1, w2=w2, combined=combined, dispatch=dict(projection_calls=len(calls)))


def fixture_summary(data):
    """Stable fixture fields shared by both arithmetic branches."""
    up_raw, up_scale = data["up"]
    down_raw, down_scale = data["down"]
    return dict(
        id=data["id"],
        seed=data["seed"],
        shapes=[list(up_raw.shape), list(up_scale.shape), list(down_raw.shape), list(down_scale.shape)],
        routes=data["ids"].tolist(),
        gains=data["gains"].tolist(),
        scales=sorted(set(up_scale.flatten().tolist() + down_scale.flatten().tolist())),
    )


def expected_routing_count(ids, experts, block=16):
    """Number of 16-row blocks alignment() will emit."""
    groups = {}
    for expert in ids.flatten().tolist():
        if not 0 <= expert < experts:
            raise ValueError("Route outside the local expert bank")
        groups[expert] = groups.get(expert, 0) + 1
    return sum(ceil(count / block) for count in groups.values())
