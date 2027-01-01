"""Diagnostic K-only comparison for the pinned #147 screen and #422 graph."""

from collections import Counter
from contextlib import contextmanager
from unittest.mock import patch

from vllm_cdna2.models.mistral5_nano.nano_full import require

ORDER = ("audit", "ordered", "ordered", "ordered", "wide", "wide", "wide", "rollback")


def schedule(reverse):
    return ORDER[:1] + (ORDER[1:-1][::-1] if reverse else ORDER[1:-1]) + ORDER[-1:]


def stress_operands():
    import torch

    x = torch.ones((17, 3072), dtype=torch.bfloat16)
    row = torch.zeros(3072, dtype=x.dtype)
    row[:5] = torch.tensor([1, -1, 2**-4, 2**-12, -(2**-17)])
    row[8::8] = 2**-24
    control = row.clone()
    control[[1, 8]] = row[[8, 1]]
    w = torch.stack([r * scale for scale in (1 / 16, 1, 16, -1 / 16, -1, -16) for r in (row, control)])
    return x, w.repeat(768, 1)


def equal(got, expected):
    import torch

    require(
        got.shape == expected.shape
        and got.dtype == expected.dtype == torch.bfloat16
        and torch.isfinite(got).all()
        and torch.equal(got.view(torch.int16), expected.view(torch.int16)),
        "Missed K repair",
    )


def corrected(backend, x, w, reference=None):
    """Time the original host size synchronization and every launched repair."""
    import torch

    y, positions, kernel = backend.screen(x, w)
    if reference is not None:
        require("v_mfma_f32" in kernel.asm["amdgcn"] and torch.isfinite(y).all(), "Wrong K estimate")
        require(
            len(positions) > 0
            and 0 <= positions[0]
            and positions[-1] < y.numel()
            and (positions.diff() > 0).all(),
            "Invalid K positions",
        )
        wrong = y.bfloat16().view(torch.int16) != reference.view(torch.int16)
        escaped = wrong.flatten().clone()
        escaped[positions] = False
        require(not escaped.any(), f"Missed {int(escaped.sum())} K flags")
    fix = backend.repair(x, w, y, positions)
    out = y.bfloat16()
    if reference is not None:
        require(fix is not None and "v_mfma" not in fix.asm["amdgcn"], "Wrong K repair")
        equal(out, reference)
    return out, len(positions), int(wrong.sum()) if reference is not None else None


def stress(original, wider):
    import torch

    from vllm_cdna2.models.mistral5_nano.ordered_mv import project

    require(torch.cuda.device_count() == 1 and "MI210" in torch.cuda.get_device_name(), "Expected one MI210")
    x, w = (v.cuda() for v in stress_operands())
    ref = project(x, w, tile_tokens=16, qkv=True)
    y, pos, _ = original.screen(x, w)
    diff = y.bfloat16() != ref
    require(
        not len(pos) and diff[:, ::2].all() and not diff[:, 1::2].any() and int(diff.sum()) == 78336,
        "Lost repeated-tie control",
    )
    fixed, selected, wrong = corrected(wider, x, w, ref)
    require(wrong == 78336, "Unexpected K estimate")
    fixed[0, 0] = 0
    try:
        equal(fixed, ref)
    except ValueError:
        pass
    else:
        raise AssertionError("Undetected K fault")
    equal(project(x, w, tile_tokens=16, qkv=True), ref)
    print("STRESS", selected, wrong, "fault detected and ordered restored", flush=True)


def check_calls(calls, keys, tail, mode):
    require(tail in (504, 384) and mode in ORDER and len(keys) == 32, "Invalid K study")
    require(
        Counter((name, n) for name, n, _, _ in calls)
        == Counter({(key, n): count for key in keys for n, count in ((512, 7), (tail, 1))}),
        "Missing K dispatch",
    )
    total = sum(n * 9216 for _, n, _, _ in calls)
    flags = sum(f for _, _, f, _ in calls)
    require((0 < flags <= total) if mode in ("audit", "wide") else flags == 0, "K fallback")
    return dict(words=total, flags=flags, changed=sum(v for _, _, _, v in calls) if mode == "audit" else None)


@contextmanager
def observe(bank, backend, keys, tail, mode):
    """Run only the selected prefill projection. Decode always goes through Bank."""
    linear = bank.linear
    calls = []

    def run(x, name, activate=False):
        if name not in keys or len(x) <= 16:
            return linear(x, name, activate)
        require(not activate and len(x) in (512, tail), "Unexpected K operands")
        ref = None if mode == "wide" else linear(x, name)
        if mode in ("audit", "wide"):
            out, flags, wrong = corrected(backend, x.contiguous(), bank[name + ".weight"], ref)
        else:
            out, flags, wrong = ref, 0, None
        calls.append((name, len(x), flags, wrong))
        return out

    report = {}
    with patch.object(bank, "linear", run):
        yield report
    require(bank.linear == linear, "K rollback failed")
    report.update(check_calls(calls, keys, tail, mode))
