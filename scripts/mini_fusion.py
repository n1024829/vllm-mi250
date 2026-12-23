"""M1.6. Compare the installed Mini DSpark fusion A and BF16 control without gating arrivals."""

import argparse
from pathlib import Path

from tests.helpers import mini_live as live
from tests.helpers.dspark_pair import require
from tests.helpers.mini_live_4k import applications, groups, work
from vllm_cdna2 import serve
from vllm_cdna2.io import read, save

ORDERS = (("control", "A"), ("A", "control"))


def trace(directory, start, arm):
    items = [dict(input_ids=[150 + i] * 128, max_tokens=64) for i in range(4)]
    live.cohort(directory, start, "warm", items, 7, sampled=False)
    serve.call("/start_profile", dict(profile_prefix="fusion", delay_iterations=0))
    try:
        _, proof = live.cohort(directory, start, "dispatch", items, 7, sampled=False)
    finally:
        serve.call("/stop_profile", {}, timeout=300)
    (path,) = (directory / "traces").glob("fusion_*.pt.trace.json")
    kernels = [e for e in read(path)["traceEvents"] if e.get("cat") == "kernel" and e.get("dur", 0) > 0]
    hits = sum("_mini_prepare" in e["name"] for e in kernels)
    require(kernels and (hits > 0) == (arm == "A"), "Wrong live fusion kernel")
    save(directory / "dispatch.json", dict(arm=arm, prepare=hits, kernels=len(kernels)))
    signature, history = live.signature(proof), work(directory, proof)
    save(directory / "pilot.json", dict(signature=signature, history=history))
    return signature, history


def compare(control, candidate):
    require(len(control) == len(candidate) == 42, "Expected two passes of C1, C2 and C4")
    report = {}
    for n in (1, 2, 4):
        left = [r for r in control if r["clients"] == n]
        right = [r for r in candidate if r["clients"] == n]
        require(len(left) == len(right) == 24 // n, "Wrong application count")
        mismatches = []
        for a, b in zip(left, right, strict=True):
            require(
                a["phase"] == b["phase"]
                and a["seed"] == b["seed"]
                and live.signature(a) == live.signature(b),
                "Greedy output or stop drift",
            )
            if a["history"] != b["history"]:
                mismatches.append(a["phase"])
        row = dict(unmatched=mismatches, matched_groups=len(left) - len(mismatches))
        # Single-client histories are deterministic. At C2/C4, ordinary scheduler
        # admission can mix a fresh prefill with a decode step and change only the
        # accepted-step grouping while outputs and stops stay equal. Retain those
        # histories for review without discarding the load.
        if n == 1 and mismatches:
            row["withheld"] = True
        else:
            row.update(control=live.stats(left), fusion=live.stats(right))
        report[str(n)] = row
    return report


def launch(directory, identity, arm, items, reverse):
    results = []
    with live.server(directory, identity, fusion=None if arm == "control" else "A") as start:
        for n in (1, 2, 4):
            live.cohort(
                directory,
                start,
                f"warm-{n}",
                [dict(input_ids=[151 + i] * 64, max_tokens=64) for i in range(n)],
                7,
                sampled=False,
            )
            for repeat in range(2):
                for index, group in enumerate(groups(items[::-1] if reverse else items, n)):
                    phase = f"app-{n}-{repeat}-{index}"
                    _, proof = live.cohort(directory, start, phase, group, 7, sampled=False, fixed=False)
                    proof["history"] = work(directory, proof)
                    save(directory / f"{phase}.json", proof)
                    results.append(proof)
    save(directory / "applications.json", results)
    return results


def assess(summary):
    """Check the runbook's paired C1/C2/C4 gates without changing defaults."""
    blocking = []
    reasons = []
    for n in ("1", "2", "4"):
        row = summary[n]
        if n == "1" and row["unmatched"]:
            blocking.append("C1: unmatched verifier work")
            continue
        control, fusion = row["control"], row["fusion"]
        if fusion["ttft_s"]["median"] > control["ttft_s"]["median"]:
            blocking.append(f"C{n}: first-token regression")
        if n == "1":
            gain = fusion["decode_tps"]["median"] > control["decode_tps"]["median"]
            if not gain:
                reasons.append("C1: decode median did not improve")
        else:
            gain = fusion["aggregate_tps"]["median"] >= control["aggregate_tps"]["median"]
            if not gain:
                blocking.append(f"C{n}: multi-client regression")
    history_variation = {n: summary[n]["unmatched"] for n in ("2", "4") if summary[n]["unmatched"]}
    return dict(
        blocking=blocking,
        candidate=not blocking and "C1: decode median did not improve" not in reasons,
        reasons=reasons + blocking,
        history_variation=history_variation,
        merge_eligible=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("applications", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    items = applications(args.applications)
    identity = live.preflight(args.output)
    pilots = []
    for arm in ORDERS[0]:
        directory = args.output / f"trace-{arm}"
        with live.server(
            directory, identity, fusion=None if arm == "control" else "A", profile=True
        ) as start:
            pilots.append(trace(directory, start, arm))
    # Concurrent arrivals can split the first scheduler admission differently
    # across fresh workers, changing per-owner verification histories. Keep the
    # pilot histories in pilot.json for review; the paired orders gate histories.
    require(pilots[0][0] == pilots[1][0], "Unmatched four-client pilot outputs")
    for index, order in enumerate(ORDERS):
        results = {arm: launch(args.output / f"{index}-{arm}", identity, arm, items, index) for arm in order}
        summary = compare(results["control"], results["A"])
        save(
            args.output / f"order-{index}.json",
            dict(order=order, summary=summary, assessment=assess(summary)),
        )
    require(
        all(not read(args.output / f"order-{i}.json")["summary"]["1"]["unmatched"] for i in range(2)),
        "Unequal single-client verifier work. Withhold affected comparisons",
    )


if __name__ == "__main__":
    main()
