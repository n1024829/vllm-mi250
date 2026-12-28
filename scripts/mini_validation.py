"""Print future Mini controls and audit synthetic summary rows. No job or device API."""

import argparse
import json
import math
from decimal import Decimal
from pathlib import Path
from statistics import median

STAGES = {"4k": 1, "shared1": 1, "chats2": 2, "shared4": 4}
ORDERS = {"AB": ("control", "candidate"), "BA": ("candidate", "control")}
CHECKS = (
    "dispatch",
    "finite",
    "exact",
    "routes",
    "mask",
    "history",
    "recovery",
    "stops",
    "isolated",
    "full_replay",
    "no_preemption",
    "quality",
    "clean",
    "uninstrumented",
)
METRICS = ("cold_s", "warm_s", "prefill_tps", "aggregate_tps", "peak_bytes")
MATCH = (
    "prefix",
    "fixture",
    "sampler",
    "seed",
    "graph",
    "tokens",
    "verified",
    "accepted",
    "rounds",
    "rows",
    "hits",
    "outputs",
)
LIMIT = 64 * 2**30


def commands():
    """Strings only. Run independently in fresh pinned workers with private mounts."""
    return {
        "component": "python -m pytest -q --tier gpu tests/gpu/test_device.py tests/gpu/test_attention.py",
        "strict": 'python -u -m scripts.mini_qualification target "$HEAD_SHA" "$SIF_SHA256" "$SLURM_JOB_ID" "$WHEEL"',
        "paired": 'python -u -m scripts.mini_qualification full "$HEAD_SHA" "$SIF_SHA256" "$SLURM_JOB_ID" "$WHEEL"',
        "4k": "python -m scripts.mini_fusion /scratch/applications.json /scratch/evidence",
        "profile": "python -m scripts.mini_profile run --checkpoint /model --output /scratch/study",
        "review": "python -m scripts.mini_profile review /scratch/study",
        "sampler": "python -m scripts.mini_sampler /scratch/applications.json /scratch/evidence",
        "shared": "python -m scripts.mini_histories shared /scratch/evidence",
        "chats": "python -m scripts.mini_histories chats /scratch/evidence",
    }


def keys():
    for stage in STAGES:
        for repeat in (1, 2):
            for order, arms in ORDERS.items():
                for arm in arms:
                    yield stage, repeat, order, arm
            yield stage, repeat, "restore", "control"


def example():
    """All numbers and identities are hypothetical, including the apparent gain."""
    records = []
    for stage, repeat, order, arm in keys():
        clients = STAGES[stage]
        rounds = clients * (128 if stage == "chats2" else 64)
        rate = 20.0 * (1.06 if arm == "candidate" and stage != "4k" else 1)
        records.append(
            dict(
                stage=stage,
                repeat=repeat,
                order=order,
                arm=arm,
                device="MI210",
                dies=1,
                model="mini-fcd43a4",
                kv="bf16",
                proposal="original-7",
                revision="mock-revision",
                image="mock-image",
                wheel="mock-wheel",
                mode="reference",
                gap=0.00001,
                fixture="mock-" + stage,
                prefix="mock-prefix",
                sampler="greedy" if stage == "4k" else "probabilistic",
                seed=7 if stage == "4k" else 1302 if stage == "chats2" else 1500,
                graph=8 * clients,
                tokens=512 * clients if stage == "chats2" else 256 * clients,
                rounds=rounds,
                verified=7 * rounds,
                accepted=3 * rounds,
                rows=8 * rounds,
                outputs="mock-" + stage + "-ids",
                hits=0 if stage == "4k" else 262304 if stage == "chats2" else 262144,
                cold_s=1 if stage == "4k" else 480,
                warm_s=0.5,
                prefill_tps=600,
                aggregate_tps=rate * clients * 0.9,
                per_user=[rate] * clients,
                peak_bytes=65000000000,
                **dict.fromkeys(CHECKS, True),
            )
        )
    return records


def positive(v):
    return type(v) in (int, float) and math.isfinite(v) and v > 0


def percent(value, reference):
    """Compare the recorded decimal values before rounding any summary statistic."""
    return Decimal(str(value)) * 100 / Decimal(str(reference))


def inspect(rows):
    """Fail closed on incomplete or incomparable exact-reader summary examples."""
    template = example()
    if not isinstance(rows, list) or len(rows) != len(template):
        return "incomplete", {}
    pairs = {}
    for expected, row in zip(template, rows, strict=True):
        if not isinstance(row, dict) or not expected.keys() <= row.keys():
            return "incomplete", {}
        if any(
            row[k] != expected[k] or type(row[k]) is not type(expected[k])
            for k in expected
            if k not in CHECKS + METRICS + ("per_user", "gap", "rounds", "rows", "accepted", "verified")
        ):
            return "mismatched", {}
        if (
            not all(type(row[k]) is int and row[k] >= 0 for k in ("rounds", "verified", "accepted", "rows"))
            or not row["rounds"]
            or row["verified"] != 7 * row["rounds"]
            or row["rows"] != 8 * row["rounds"]
            or row["accepted"] > row["verified"]
            or not row["accepted"] <= row["tokens"] <= row["accepted"] + row["rounds"]
        ):
            return "mismatched", {}
        if (
            not all(row[k] is True for k in CHECKS)
            or not all(positive(row[k]) for k in METRICS)
            or row["peak_bytes"] >= LIMIT
            or not isinstance(row["per_user"], list)
            or len(row["per_user"]) != STAGES[row["stage"]]
            or not all(map(positive, row["per_user"]))
            or type(row["gap"]) not in (int, float)
            or not 0 <= row["gap"] < 0.02
        ):
            return "failed", {}
        pairs.setdefault((row["stage"], row["repeat"], row["order"]), {})[row["arm"]] = row
    summary = {}
    for stage in STAGES:
        summary[stage] = {}
        for order in ORDERS:
            rates = []
            for repeat in (1, 2):
                pair = pairs[stage, repeat, order]
                a, b = pair["control"], pair["candidate"]
                restored = pairs[stage, repeat, "restore"]["control"]
                if any(a[k] != b[k] or a[k] != restored[k] for k in MATCH):
                    return "mismatched", {}
                recovery = [percent(restored[k], a[k]) for k in METRICS]
                recovery.extend(
                    percent(x, y) for x, y in zip(restored["per_user"], a["per_user"], strict=True)
                )
                if not all(95 <= ratio <= 105 for ratio in recovery):
                    return "failed", {}
                worst = min(
                    [percent(x, y) for x, y in zip(b["per_user"], a["per_user"], strict=True)]
                    + [percent(b["aggregate_tps"], a["aggregate_tps"])]
                )
                if (
                    worst < (105 if stage != "4k" else 98)
                    or percent(b["prefill_tps"], a["prefill_tps"]) < 98
                    or b["peak_bytes"] > a["peak_bytes"] + 256 * 2**20
                    or any(percent(b[k], a[k]) > 105 for k in ("cold_s", "warm_s"))
                ):
                    return "failed", {}
                rates.append(float((worst - 100) / 100))
            summary[stage][order] = {"minimum": min(rates), "median": median(rates), "maximum": max(rates)}
    return "consistent synthetic example", summary


def examples():
    out = {}
    for name in ("valid", "incomplete", "mismatched", "failed"):
        rows = example()
        if name == "incomplete":
            rows.pop()
        if name == "mismatched":
            rows[1]["verified"] -= 1
        if name == "failed":
            rows[1]["gap"] = 0.02
        verdict, summary = inspect(rows)
        out[name] = dict(verdict=verdict, by_order=summary)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--show-fixture", action="store_true")
    group.add_argument("--review-example", type=Path)
    args = parser.parse_args()
    if args.review_example:
        verdict, summary = inspect(json.loads(args.review_example.read_text(encoding="utf-8-sig")))
        print(json.dumps(dict(hypothetical=True, verdict=verdict, by_order=summary), allow_nan=False))
        if verdict != "consistent synthetic example":
            raise SystemExit(1)
    else:
        print(
            json.dumps(
                example()
                if args.show_fixture
                else dict(hypothetical=True, commands=commands(), examples=examples()),
                allow_nan=False,
                indent=2,
            )
        )
