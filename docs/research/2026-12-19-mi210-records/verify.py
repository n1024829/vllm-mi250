"""Recompute the published MI210 checks from the portable, redacted records."""

import hashlib
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
CASES = {"code", "english", "french", "json", "maths"}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def load(name):
    return json.loads((ROOT / name).read_bytes())


def check_nano(data):
    cpu = data["cpu"]
    encoded = json.dumps(cpu, sort_keys=True, separators=(",", ":"), allow_nan=False)
    check(hashlib.sha256(encoded.encode()).hexdigest() == data["reference_cases"], "CPU case digest changed")
    check(set(cpu) == CASES and data["tensors"] == 58504, "Missing cases or target weights")
    check(data["verified_clears"] == [72, 72] and len(data["passes"]) == 2, "Missing clean pass")
    graph = data["graph_check"]
    check(
        graph["verified"] and graph["matches_reference"] and graph["replays"] == [35, 40],
        "Missing graph checks",
    )
    check(
        graph["hidden_mismatches"] == dict.fromkeys(CASES, 0)
        and graph["top_two_equal"] == dict.fromkeys(CASES, True),
        "Graph disagreement",
    )
    first, second = data["passes"]
    check(
        first == second == graph["eager"] == graph["graph"] and set(first) == CASES, "Repeat or graph drift"
    )
    errors = []
    for case, ref in cpu.items():
        row = first[case]
        check(
            row["finish"] == ref["finish"] == "length"
            and row["tokens"] == ref["tokens"]
            and len(ref["tokens"]) == 8,
            f"Token or stop mismatch on {case}",
        )
        check(len(row["scores"]) == len(ref["scores"]) == 8, "Incomplete scores")
        for i, (x, y) in enumerate(zip(row["scores"], ref["scores"]), 1):
            gap = abs(x - y)
            check(gap <= 0.10, f"Score mismatch on {case} at {i}")
            errors.append((gap, case, i))
    print("Nano matched 40/40 twice. Largest gap, case and position", max(errors))
    print("JSON decision 8", first["json"]["tokens"][-1])
    for label in ("diagnostic_64", "failed_baseline_64"):
        modes = data[label]
        for case in ("english", "code"):
            hashes = set()
            speeds = []
            for mode in ("eager", "graph"):
                trials = [t for t in modes[mode] if t["case"] == case]
                check([t["trial"] for t in trials] == [0, 1, 2], "Missing timing trials")
                for t in trials:
                    check(
                        t["tokens"] == 64
                        and t["finish"] == "length"
                        and t["decode_seconds"] > 0
                        and t["ttft"] > 0
                        and math.isclose(t["decode_tps"], 63 / t["decode_seconds"]),
                        "Invalid timing",
                    )
                    hashes.add(t["digest"])
                speeds.append(median(t["decode_tps"] for t in trials))
            check(len(hashes) == 1, "Long token sequences disagree")
            ttft = median(t["ttft"] for t in trials)
            print(
                label,
                case,
                f"eager {speeds[0]:.2f}, graph {speeds[1]:.2f} tokens/s,"
                f" {speeds[1] / speeds[0]:.2f}x, graph TTFT {ttft:.2f} s",
            )


def check_mini(data):
    reader = data["reader"]
    check(len(reader["exact"]) == 6 and all(reader["exact"].values()), "Reader mismatch")
    check(
        reader["selected"] == "q8local"
        and reader["sites"]["q8local"] == data["active_site"]
        and data["q8local_widths"] == [1, 2],
        "Reader selection",
    )
    check(
        data["passed"]
        and data["cache_bindings_verified"]
        and data["preemptions"] == 0
        and data["replicas_tested"] == 1
        and data["chats_per_replica"] == 2
        and data["reported_cache_tokens"] >= 2 * 262144,
        "Replica check",
    )
    check(
        len(data["cold"]) == 2
        and all(r["correct"] and r["prompt"] == 262144 and r["cached"] == 0 for r in data["cold"]),
        "Cold lookup mismatch",
    )
    print(
        "Mini cold seconds",
        [round(r["seconds"], 2) for r in data["cold"]],
        f"peak {data['sampled_peak_bytes'] / 2**30:.2f} GiB",
    )
    for key, count in (("solo", 1), ("burst", 2)):
        pairs = reader["timings"][key]
        ratios = [p["q8local"] / p["original"] for p in pairs]
        wins = sum(r < 1 for r in ratios)
        check(len(pairs) == 12 and wins >= 9 and median(ratios) <= 0.95, "Reader speed check")
        phase = data[key]
        rows = phase["requests"]
        check(
            len(rows) == count
            and phase["overlap_s"] > 0
            and all(
                r["cached"] >= 262144
                and r["decode_tps"] > 0
                and 0 < r["ttft_s"] < r["seconds"]
                and r["tokens"] == 512
                and r["finish"] == "length"
                for r in rows
            ),
            "Warm request",
        )
        window = sum(r["tokens"] for r in rows) / phase["aggregate_tps"]
        check(
            max(r["seconds"] for r in rows) <= window + 1e-6
            and window <= sum(r["seconds"] for r in rows) + 1e-6,
            "Invalid aggregate rate",
        )
        print(
            "Mini",
            key,
            f"{wins}/12 reader wins, decode tokens/s",
            [round(r["decode_tps"], 2) for r in rows],
            f"aggregate {phase['aggregate_tps']:.2f}",
        )


def check_arithmetic(data):
    writer = data["writer"]
    check(
        len(writer["checks"]) == 16 and all(r["count"] == 0 for r in writer["checks"]),
        "Isolated writer mismatch",
    )
    check(len(writer["kernels"]) == 4 and all(k["spills"] == 0 for k in writer["kernels"]), "Writer kernels")
    (timing,) = [t for t in writer["timings"] if t["rows"] == 1 and not t["expanded"] and not t["fp32"]]
    print("Writer medians in microseconds", [round(median(t), 2) for t in timing["trials_us"]])
    check(data["router"] == dict(samples=1048576, gains=0, ids=0, sigmoid=0), "Router mismatch")
    rows = [r for history in data["layer_zero"].values() for r in history]
    check(
        len(rows) == 65
        and all(
            r["cpu_ok"] == r["device_ok"] and r["device_y"] == r["rms"] == r["isolated_mem"] == 0
            for r in rows
        ),
        "Layer-zero mismatch",
    )
    print(
        "Layer-zero live state differences",
        sum(not r["device_ok"] for r in rows),
        "of 65, largest absolute difference",
        max(r["max_abs"] for r in rows),
    )


if __name__ == "__main__":
    check_nano(load("nano.json"))
    check_mini(load("mini.json"))
    check_arithmetic(load("arithmetic.json"))
