"""Historical comparison fixtures only. No selector or serving integration."""
from scripts.dspark_pair import require
from scripts.fusion_bench import KERNELS


# The two fixed public benchmark prompts rendered by the pinned Mini tokenizer.
PROMPTS = ("cb1525287feec61b8789bac380fb588bd60e8f92eb9cabd6c8ce6afc21e1cf87",
           "1f0855d948c4c6da4c5aacca7ddd5005396ad6fc0eee44f73ec92c22ca3da0b2")
VERSION = "0.35.0+rocm101"
MODE = "decode-graph"


def dispatch_counts(variant):
    """Exact per-visit counts. Reject either partial fallback in the AB arm."""
    require(variant in ("control", "A", "B", "AB"), "unknown Mini fusion")
    active = ("A", "B") if variant == "AB" else (variant,)
    return {"_grouped_mm": 2, "_quantize_rows": 1 if "A" in active else 2,
            **{v: int(k in active) for k, v in KERNELS.items()}}


def expected_counts(arm, steps):
    require(steps > 0, "Empty trace")
    expected = dispatch_counts(arm)
    return {name: 48 * steps * factor for name, factor in expected.items()}


def kernel_counts(events, arm, steps):
    expected = expected_counts(arm, steps)
    counts = dict.fromkeys(expected, 0)
    times = dict.fromkeys(expected, 0.0)
    for e in events:
        if e.get("cat") == "kernel":
            name = e["name"].removesuffix(".kd")
            if name in counts:
                counts[name] += 1
                times[name] += e["dur"] / 1000
    for name, factor in expected.items():
        require(counts[name] == factor, "unexpected dispatch count " + name)
    return counts, times
