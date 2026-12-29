"""Offline Mini paired-logit diagnostics. No device imports or model promotion."""

import argparse
import json
import math
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path

import numpy as np

from vllm_cdna2.models.inkling2_mini.parity_check import scores

SLICES = ("prose", "code", "reasoning", "retrieval", "edit", "warm")
WIDTH = 32
CONTROL = 8
HOLDOUT = 32
LIMITS = {"kl": 1e-5, "top5_loss": 0.01, "p99": 0.005, "ppl_increase": 0.001}
REFERENCE = "thinkingmachines/Inkling-2-Mini@fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"


@dataclass(frozen=True)
class Pair:
    seed: int
    teacher: np.ndarray
    candidate: np.ndarray
    chosen: np.ndarray
    expected: tuple[int, ...]
    original: tuple[int, ...]
    generated: tuple[int, ...]
    recovered: tuple[int, ...]
    first_stage: str | None = None
    stale: bool = False
    bad_mask: bool = False


def log_probs(x):
    # Subtract the max before logsumexp, including on large, offset logits.
    z = x.astype(np.float64) - x.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def compare(pair):
    a, b, y = pair.teacher, pair.candidate, pair.chosen
    if (
        a.ndim != 2
        or a.shape != b.shape
        or a.shape[1] < 5
        or not len(a)
        or y.shape != (len(a),)
        or y.dtype.kind not in "iu"
        or (y < 0).any()
        or (y >= a.shape[1]).any()
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("Invalid paired logits or token")
    p, q = log_probs(a), log_probs(b)
    if not np.isfinite(p).all() or not np.isfinite(q).all():
        raise ValueError("Nonfinite log probability")

    def top(x):
        return np.argsort(-x, axis=1, kind="stable")[:, :5]

    r, c = top(p), top(q)
    rows = np.arange(len(a))
    margin = p[rows, r[:, 0]] - p[rows, r[:, 1]]
    flips = r[:, 0] != c[:, 0]
    delta = p[rows, y] - q[rows, y]
    changed = np.flatnonzero((a != b).any(axis=1))
    first = next((i for i, (x, z) in enumerate(zip_longest(pair.original, pair.generated)) if x != z), None)
    return dict(
        kl=(np.exp(p) * (p - q)).sum(axis=1),
        top5_loss=1 - (r[:, :, None] == c[:, None, :]).any(axis=2).mean(axis=1),
        delta=delta,
        flips=int(flips.sum()),
        high=int((flips & (margin >= 0.1)).sum()),
        first_logit=int(changed[0]) if changed.size else None,
        first_token=first,
        stop=any(not t or t[-1] != 0 or 0 in t[:-1] for t in (pair.original, pair.generated)),
        answer=pair.original != pair.expected or pair.generated != pair.expected,
        recovery=pair.generated != pair.recovered,
        stale=pair.stale,
        bad_mask=pair.bad_mask,
        stage=pair.first_stage,
    )


def seed_range(section, calibration):
    start = 10000 * (1 + SLICES.index(section)) + (0 if calibration else 1000)
    return range(start, start + (CONTROL if calibration else HOLDOUT))


def summary(samples):
    delta = np.concatenate([s["delta"] for s in samples])

    def means(key):
        return np.array([s[key].mean() for s in samples])

    def se(key):
        return float(means(key).std(ddof=1) / math.sqrt(len(samples)))

    return dict(
        kl=float(means("kl").mean()),
        top5_loss=float(means("top5_loss").mean()),
        p99=float(np.quantile(abs(delta), 0.99, method="higher")),
        max_gap=float(abs(delta).max()),
        ppl_increase=math.expm1(float(delta.mean())) if delta.mean() < 700 else None,
        log_ppl_change=float(delta.mean()),
        prompt_se={k: se(k) for k in ("kl", "delta", "top5_loss")},
        **{
            k: sum(int(s[k]) for s in samples)
            for k in ("flips", "high", "stop", "answer", "recovery", "stale", "bad_mask")
        },
    )


def evaluate(section, calibration, held_out):
    """Consume one pair at a time. Verdict applies only to the reduced control."""
    missing = {"diagnostic": "inconclusive", "reason": "calibration or coverage"}
    if calibration is None or held_out is None:
        return missing
    samples = []
    first = None
    for control, stream in ((True, calibration), (False, held_out)):
        for seed, pair in zip_longest(seed_range(section, control), stream):
            if seed is None or pair is None or pair.seed != seed or len(pair.teacher) != WIDTH:
                return missing
            s = compare(pair)
            exact = (
                s["first_logit"] is None
                and s["first_token"] is None
                and not s["stage"]
                and not any(s[k] for k in ("stale", "answer", "stop", "recovery", "bad_mask"))
            )
            if control:
                if not exact:
                    return missing
                continue
            if not exact and first is None:
                first = {"seed": seed, **{k: s[k] for k in ("stage", "first_logit", "first_token")}}
            samples.append(s)
    report = summary(samples)
    failures = [k for k, limit in LIMITS.items() if report[k] is None or report[k] > limit]
    failures.extend(k for k in ("high", "stop", "answer", "recovery", "stale", "bad_mask") if report[k])
    if any(s["stage"] and s["first_logit"] is None and s["first_token"] is None for s in samples):
        failures.append("unexplained stage")
    if report["max_gap"] >= 0.02 or report["flips"]:
        failures.append("strict teacher")
    return dict(
        diagnostic="fail" if failures else "pass",
        failures=failures,
        first=first,
        positions=WIDTH * len(samples),
        prompts=len(samples),
        **report,
    )


def main():
    from scripts.mini_quality_controls import FAULTS, run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fault", choices=FAULTS)
    parser.add_argument("--trace", type=Path, help="Optional private 16-decision Mini parity record")
    args = parser.parse_args()
    result = {
        "fixture": "mini-cpu-v1",
        "reference": REFERENCE,
        "qualification": "inconclusive",
        "fault": args.fault,
        "slices": run(args.fault),
    }
    if args.trace:
        result["failed_trace_decisions"] = scores(json.loads(args.trace.read_text(encoding="utf8")))
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    if result.get("failed_trace_decisions") or any(
        v["diagnostic"] != "pass" for v in result["slices"].values()
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
