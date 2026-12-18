"""Read the December compact exports only. Never open a device or rewrite evidence."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

from cdna2.io import read, sha
from scripts.dspark_pair import require
from scripts.mi210 import wave_compare
from scripts.mini_load import SEEDS


def checked(path):
    require(sha(path) == path.with_suffix(".sha256").read_text().split()[0], "Changed compact evidence")
    return read(path)


def verify(root):
    require(sha(root/"closeout.sha256") == "823ca59e6a6663d6cf228fc913c828a59c355e7389473fab9df8f8a851cff935",
            "Different December manifest")
    members = {}
    for line in (root/"closeout.sha256").read_text().splitlines():
        expected, name = line.split()
        path = root/name
        require(path.resolve().is_relative_to(root.resolve()) and name not in members
                and sha(path) == expected, "Invalid closeout")
        if name.endswith(".checked.json"):
            checked(path)
        members[name] = expected
    require(len(members) == 28 and sum(n.endswith(".checked.json") for n in members) == 14,
            "Incomplete December closeout")
    return members


def stats(rows, n):
    for r in rows:
        require(all(0 < r[k] < math.inf for k in ("ttft", "server", "decode"))
                and all(math.isclose(r[k], n/r[t]) for k, t in
                        (("client_tps", "ttft"), ("server_tps", "server"))), "Invalid fresh rate")
    result = {k: median(r[k] for r in rows) for k in ("ttft", "server", "decode")}
    return dict(result, client_tps=n/result["ttft"], server_tps=n/result["server"])


def paired(a, b):
    result = {}
    for key in ("ttft", "server", "decode", "client_tps", "server_tps"):
        ratios = [y[key]/x[key] for x, y in zip(a, b, strict=True)]
        omitted = [median(ratios[:i]+ratios[i+1:]) for i in range(len(ratios))]
        result[key] = dict(ratios=ratios, median=median(ratios), leave_one_out=[min(omitted), max(omitted)])
    return result


def prefill(root):
    jobs = ("prefill-control-0", "prefill-0", "prefill-1", "prefill-control-1")
    starts = [checked(root/(j+".checked.json")) for j in jobs]
    lengths = (512, 768, 1024, 4096, 8192)
    for job, s in zip(jobs, starts):
        require(s["job"] == job and s["verified"] is True and s["requests"] == 15
                and set(s["timings"]) == set(map(str, lengths))
                and 0 < s["peak_hbm_bytes"] <= 64*2**30, "Wrong launch")
    data = {}
    for n in lengths:
        rows = [s["timings"][str(n)]["samples"] for s in starts]
        require(all(len(r) == 3 for r in rows), "Incomplete repeats")
        orders = [paired(rows[0], rows[1]), paired(rows[3], rows[2])]
        for order, i in enumerate((1, 3)):
            proof = starts[i]["comparison"]
            ref = proof["ratios"][f"prefill/1/{n}"]
            require(proof["output_parity"] is True and proof["order"] == order
                    and proof["candidate"] == "prefill" and proof["control"] == "prefill-control"
                    and all(math.isclose(orders[order][k]["median"], ref[v]) for k, v in
                            (("ttft", "ttft_s"), ("server", "server_prefill_s"), ("decode", "decode_tps"))),
                    "Parity or paired timing mismatch")
        a, b = rows[0]+rows[3], rows[1]+rows[2]
        data[n] = dict(starts={j: stats(r, n) for j, r in zip(jobs, rows)}, orders=orders,
                       pooled=[stats(a, n), stats(b, n)], paired=paired(a, b),
                       budget_s={goal: n/goal for goal in (3000, 5000)})
    return dict(peak_gib={j: s["peak_hbm_bytes"]/2**30 for j, s in zip(jobs, starts)}, lengths=data)


def shared(v):
    require(v["ok"] and v["complete"] and not v["synthetic"] and v["timing_eligible"] is False
            and v["drain"] == [8, 16, 24, 32] and v["reuse"] == [0, 16384], "Invalid long diagnostic")
    phases = [3, 4, 5, 6, 7, 8]+[9]*4+[10]+[11]*4
    hits = [0, 262144, 262144, 262624]+[262144]*11
    admissions = []
    for i, h, r in zip(phases, hits, v["cache"], strict=True):
        n = 262656 if i <= 7 else 262176
        require(r["same_key"] is True and (r["phase"], r["hit"], r["prompt"], r["bound"]) ==
                (f"measured-{i}", h, n, n-1), "Admission mismatch")
        admissions.append(dict(phase=i, hits=h, fresh=n-h))
    counts = v["counts"]
    require(set(counts) == {f"measured-{i}" for i in range(12)}
            and all(r["clipped"] == 0 and r["full"] == r["decode"] > 0 for r in counts.values())
            and counts["measured-3"]["prefill"] == 65 and [r["hits"] for r in v["retrieval"]] == hits[:4],
            "Incomplete replay or retrieval")
    warm = v["warm_512"]
    require(warm["hits"] == 262144 and warm["tokens"] == 256 and 0 < warm["ttft"] < warm["elapsed"],
            "Invalid warm suffix")
    groups = []
    for (seed, clients), row in zip(((s, c) for s in (121705, 121706) for c in (1, 4)),
                                    v["branches"], strict=True):
        req = row["requests"]
        require((row["seed"], row["clients"], len(req), row["hits"]) == (seed, clients, clients, 262144)
                and all(r["tokens"] == 256 and 0 < r["ttft"] < r["elapsed"] and r["decode_tps"] > 0
                        for r in req), "Invalid sibling")
        groups.append(dict(seed=seed, clients=clients, ttft=median(r["ttft"] for r in req),
                           decode=median(r["decode_tps"] for r in req), aggregate=row["aggregate"]))
    return dict(admissions=admissions, full=sum(r["full"] for r in counts.values()), peak_gib=v["peak"]/2**30,
                cold_ttft=v["retrieval"][0]["ttft"], cold_client_tps=262656/v["retrieval"][0]["ttft"],
                warm=warm, branches=groups, queue_s=None, chunk_times=None)


def wave(root):
    orders = wave_compare.compare(root)
    require(orders == read(root.parent/"orders.json"), "Different wave comparison")
    curves = []
    for i, job in enumerate(("packed-0", "bf16-1")):
        base = checked(root/f"bf16-{i}.checked.json")["curve"]["application"]["4"]
        reports = checked(root/(job+".checked.json"))["serving"]["results"]["application/4"]
        by_seed = {}
        for j, seed in enumerate(SEEDS):
            row, = [r for r in base if r["seed"] == seed]
            require(row["requests"] == row["identical"] == 12, "Incomplete control")
            by_seed[seed] = dict(control=row, **{
                arm: {key: values[j] for key, values in reports[arm]["paired_by_seed"].items()}
                for arm in ("packed", "argmax")})
        curves.append(by_seed)
    return dict(orders=orders, application4=curves)


def sampler(path):
    require(sha(path) == "f0431dd5e171ed645286708d9f4e02094680ca31fd8271df78a3f83ef4e98f8b",
            "Expected the audited r2 summary")
    s = checked(path)
    d, = s["decisions"]
    c = d["comparison"]
    require(not s["synthetic"] and [(r["config"], r["status"]) for r in s["attempts"]
            if r["stage"] == "screen"] == [("bf16/greedy", "passed"), ("bf16/probabilistic", "passed")]
            and d["stage"] == "sampler" and d["winner"] == "bf16/greedy"
            and not c["eligible"] and not c["advance"] and c["matched_c1"] == 3
            and c["completed"] == {"1": [5, 4], "4": [5, 4]} and c["ttft"]["4"] > 1.05,
            "Unexpected sampler decision")
    return c


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("combined", type=Path)
    parser.add_argument("study_summary", type=Path)
    args = parser.parse_args()
    root = args.combined
    verify(root)
    print(json.dumps(dict(prefill=prefill(root/"pf2"), shared=shared(checked(
        root/"ready/long-headroom.checked.json")["long-headroom"]), wave=wave(root/"r1"),
        sampler=sampler(args.study_summary)), indent=2, allow_nan=False))
