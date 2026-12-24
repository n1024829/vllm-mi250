"""M1.5. Recheck seven-proposal drafting at a fixed target temperature of one."""

import argparse
from pathlib import Path

from tests.helpers import mini_dspark_bench
from tests.helpers import mini_live as live
from tests.helpers.dspark_pair import require
from tests.helpers.mini_live_4k import applications, groups, work
from vllm_cdna2.io import read, rows, save
from vllm_cdna2.models.inkling2_mini import dspark_observe as obs
from vllm_cdna2.models.inkling2_mini import dspark_proof

ORDERS = (("greedy", "probabilistic"), ("probabilistic", "greedy"))


def cases(items, reverse):
    # Eight non-tool applications for the sampled comparison. Never execute model output.
    items = [r for r in items if not r["tool"] and not r["held_out"]]
    require(len(items) == 8, "Expected eight development prompts")
    if reverse:
        items.reverse()
    for fixed in (True, False):
        for clients in (1, 4):
            for i, group in enumerate(groups(items, clients)):
                yield (
                    f"{'fixed' if fixed else 'natural'}-{clients}-{i}",
                    ([dict(r, max_tokens=32) for r in group] if fixed else group),
                    fixed,
                )


def check_positions(directory, phase, expected=4):
    """Replay scheduler events in issue/return order including async lookahead."""
    owners = {}
    workers = iter(row for row in rows(directory / obs.WORKER) if row["phase"] == phase)
    pending = {}
    for row in rows(directory / obs.SCHEDULE):
        if row["phase"] != phase:
            continue
        seq = row["seq"]
        if not row["returned"]:
            worker = next(workers)
            pending[seq] = worker
            slots = {s["owner_sha256"]: s for s in worker["slots"]}
            for s in row["slots"]:
                name = s["owner_sha256"]
                slot = slots[name]
                if s["admitted"]:
                    require(name not in owners, "Duplicate frozen admission")
                    owners[name] = dspark_proof._Owner(slot["slot"], 128, 64, phase, 0)
                owners[name].issue(seq, s, slot, phase, worker["requested_steps"], concurrent=True)
        else:
            slots = pending.pop(seq)["slots"]
            for s, slot in zip(row["slots"], slots, strict=True):
                owners[s["owner_sha256"]].complete(seq, s, slot, any(w["incoming"] for w in slots))
    require(
        len(owners) == expected
        and not pending
        and next(workers, None) is None
        and all(o.finished and not o.holds for o in owners.values()),
        "Missing frozen returns",
    )


def rollback(before, after, counts, probe):
    require(
        [live.signature(proof) for proof in before] == [live.signature(proof) for proof in after],
        "Changed frozen-prefix replay",
    )
    require(
        len(counts) == 4 and any(k < 7 for path in [*counts.values(), *probe.values()] for k in path[:-1]),
        "No nonterminal rejection observed",
    )


def histories(directory, proofs):
    result = {}
    for proof in proofs:
        result.update(work(directory, proof))
    return result


def launch(directory, identity, arm, items, seed, reverse):
    measured = {}
    with live.server(directory, identity, sampler=arm) as start:
        frozen = [dict(input_ids=[151 + i] * 128, max_tokens=64) for i in range(4)]
        # One prefix at a time keeps the seeded temperature-one replay on a
        # fixed batch shape; the shrink probe and cohorts keep their real loads.
        before = []
        for index, row in enumerate(frozen):
            phase = f"before-{index}"
            _, proof = live.cohort(directory, start, phase, [row], seed)
            check_positions(directory, phase, 1)
            before.append(proof)
        _, shrink = live.cohort(
            directory,
            start,
            "shrink",
            mini_dspark_bench.drain_probe(arm == "probabilistic"),
            121700,
            drain=True,
        )
        after = []
        for index, row in enumerate(frozen):
            phase = f"after-{index}"
            _, proof = live.cohort(directory, start, phase, [row], seed)
            check_positions(directory, phase, 1)
            after.append(proof)
        rollback(before, after, histories(directory, after), work(directory, shrink))
        for phase, group, fixed in cases(items, reverse):
            _, proof = live.cohort(directory, start, phase, group, seed, fixed=fixed)
            proof["history"] = work(directory, proof)
            save(directory / f"{phase}.json", proof)
            measured[phase] = proof
    return measured


def compare(control, candidate):
    require(control.keys() == candidate.keys() and len(control) == 20, "Incomplete sampled campaign")
    report = {}
    for kind in ("fixed", "natural"):
        for clients in (1, 4):
            prefix = f"{kind}-{clients}-"
            keys = [k for k in control if k.startswith(prefix)]
            require(len(keys) * clients == 8, "Missing matched group")
            for k in keys:
                a, b = control[k], candidate[k]
                require(
                    a["seed"] == b["seed"]
                    and a["clients"] == b["clients"] == clients
                    and [r["prompt"] for r in a["requests"]] == [r["prompt"] for r in b["requests"]],
                    "Changed sampled inputs",
                )
            groups_a = [control[k] for k in keys]
            groups_b = [candidate[k] for k in keys]
            left, right = live.stats(groups_a), live.stats(groups_b)
            equal = sum(a["history"] == b["history"] for a, b in zip(groups_a, groups_b, strict=True))
            # Sampling changes actual proposal work. Do not call a workload difference a kernel gain.
            joint = [
                (a, b)
                for a, b in zip(groups_a, groups_b, strict=True)
                if all(r["finish"] == "stop" for r in a["requests"] + b["requests"])
            ]
            report[prefix[:-1]] = dict(
                greedy=left,
                probabilistic=right,
                matched_histories=equal,
                groups=len(keys),
                joint_completions=len(joint),
                joint_elapsed_ratio=live.spread(
                    b["requests"][0]["elapsed"] / a["requests"][0]["elapsed"] for a, b in joint
                )
                if joint and clients == 1
                else None,
                ttft_ratio=right["ttft_s"]["median"] / left["ttft_s"]["median"],
                lost_completions=right["stops"] < left["stops"],
            )
    return report


def assess(summary):
    """Evaluate the runbook's automatic gates; answer quality remains manual."""
    blocking = []
    reasons = []
    for key, row in summary.items():
        if row["lost_completions"]:
            blocking.append(f"{key}: lost completions")
        if row["ttft_ratio"] > 1.05:
            blocking.append(f"{key}: first-token ratio above 1.05")
    c1 = summary.get("natural-1")
    joint = c1["joint_elapsed_ratio"] if c1 else None
    if not joint or joint["median"] > 1.05:
        blocking.append("natural-1: C1 loss or no joint completion")
    c4 = summary.get("natural-4")
    gain = (
        c4["probabilistic"]["aggregate_tps"]["median"] / c4["greedy"]["aggregate_tps"]["median"]
        if c4 and c4["greedy"]["aggregate_tps"]["median"] > 0
        else 0.0
    )
    if gain < 1.05:
        reasons.append("natural-4: C4 throughput gain below 5%")
    reasons.extend(blocking)
    return dict(
        blocking=blocking,
        c4_gain=gain,
        candidate=not blocking and gain >= 1.05,
        reasons=reasons,
        quality_review="pending",
        merge_eligible=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("applications", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    items = applications(args.applications)
    identity = live.preflight(args.output)
    for index, order in enumerate(ORDERS):
        seed = 181211 + index
        runs = {
            arm: launch(args.output / f"{index}-{arm}", identity, arm, items, seed, index) for arm in order
        }
        summary = compare(runs["greedy"], runs["probabilistic"])
        save(
            args.output / f"order-{index}.json",
            dict(
                order=order,
                seed=seed,
                summary=summary,
                assessment=assess(summary),
                quality_review="pending",
            ),
        )
    if any(read(args.output / f"order-{i}.json")["assessment"]["blocking"] for i in range(2)):
        raise ValueError("Sampling gate failed; retain greedy")


if __name__ == "__main__":
    main()
