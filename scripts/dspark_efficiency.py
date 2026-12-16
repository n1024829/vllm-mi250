"""Offline Mini application diagnostics from the four successful December graph exports.

Extends the overnight speed-study analysis with matched request, counter, stop
and proof checks. No server imports, extraction, network, private token data or
writes to the evidence tree. The archive list deliberately excludes b0 C2.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median
from zipfile import ZipFile

from cdna2.io import digest, read, save, sha
from scripts.dspark_cost import WIDTHS, prefix_bounds, prefix_histogram, renewal

JOBS = {
    ("b0", 3, 1): "0a1f4d899ec221dfd1ff2e730b2db78a67f8f868d7c6db9c6f11016b20153483",
    ("b2", 5, 1): "1e2a58432f55f87451b391d3684763344f7c0a294f6b416799f370d05f7c310f",
    ("b2", 3, 2): "9414d11539e4b23060a06b42ac62c6011d64947970ebecdf56a7b5d7da182190",
    ("b2", 5, 2): "0873605f62ae6f24f001aaadde23198bb224689bffd7ed2ec2218930ab544a56",
}
SITE = "9f28a1f43fd8a34c20b19ef7b53e056f5c406191422fb2008dce7e371ae163c5"
PLAN = "257ca282b8ccc394276167e0a3dbfef4e719f2c88bd2f9b33ec5f272ebc2ee40"
INPUTS = "6ee8935e2be0c84b9a94b020841f1129564087ddf4d75437fb711c2ca4c476e2"
ANSWERS = "3022f0aeed3e78049198b416cb5675f8bbdf7a671bf18e6d7bc46cbfca6dbdef"
CATALOG = Path(__file__).resolve().parents[1] / "configs/dspark-workloads.json"
ARMS = ("none", "dspark")
METRICS = ("decode_tps", "throughput_tps", "ttft_s", "total_s")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def verify_members(z):
    sums = json.loads(z.read("SHA256SUMS.json"))
    names = z.namelist()
    require(len(set(names)) == len(names) and set(names) == set(sums) | {"SHA256SUMS.json"}
            and all(hashlib.sha256(z.read(n)).hexdigest() == h for n, h in sums.items()),
            "Missing, duplicate or corrupted archive member")


def checked_job(root, key, starts):
    run, repeats, clients = key
    name = f"native-r{repeats}-c{clients}-graph"
    base = root / run
    path = base / "exports" / (name + ".zip")
    require(sha(path) == JOBS[key] and path.with_suffix(".zip.sha256").read_text().split()
            == [JOBS[key], path.name], "Unrecognised native archive")
    selected = read(base / "selection.json")
    receipt = read(base / "inventory-verified.json")
    require(receipt["verified_guest"] is True and receipt["selection"] == sha(base / "selection.json")
            and receipt["site"] == selected["site"] == SITE and selected["inputs_sha256"] == INPUTS
            and selected["native_plan"] == PLAN == digest({k: v for k, v in selected.items() if k != "native_plan"}),
            "Changed build or native plan")
    with ZipFile(path) as z:
        verify_members(z)
        require(json.loads(z.read("plan.json"))["sites"]["mini-parity"] == SITE, "Wrong graph site")
        job = json.loads(z.read("status.json"))[name]
        require(job["state"] == "pass" and job["code"] == 0, "Unsuccessful job")
        meta = job["detail"]
        member = name + "/result.json"  # Earlier successful jobs recur in later snapshots.
        require(meta["report_sha256"] == json.loads(z.read("index.json"))["raw"][member]
                and meta["native_plan"] == PLAN and meta["answers_sha256"] == ANSWERS
                and meta["mode"] == "decode-graph" and meta["graph_only"] is True
                and (meta["repeats"], meta["concurrency"], meta["measured_batches"])
                == (repeats, clients, 12 * repeats // clients), "Mismatched native report")
        require(len(meta["starts"]) == len(set(meta["starts"])) == 4
                and not starts.intersection(meta["starts"]), "Reused engine")
        starts.update(meta["starts"])
        report = json.loads(z.read(member))
        record = dict(archive=path.relative_to(root).as_posix(), archive_sha256=JOBS[key],
                      raw_report_sha256=meta["report_sha256"], export_sha256=hashlib.sha256(z.read(member)).hexdigest(),
                      earlier_results_excluded=sorted(n for n in z.namelist()
                          if n.startswith("native-") and n.endswith("/result.json") and n != member))
    return report, record


def positions(row):
    return [row["counters"][f"pos{i}"] for i in range(7)]


def checked_pairs(report, repeats, clients, catalog, outcomes):
    require(report["source"] == "device" and report["diagnostic"] is True and report["graph_only"] is True
            and report["eager_sha256"] is None and len(report["draft_proofs"]) == 2, "Wrong source or mode")
    labels = sorted(catalog)
    groups = [labels[i:i+clients] for i in range(0, len(labels), clients)] * repeats
    pairs = report["pairs"]
    require(len(pairs) == 2 * len(groups), "Incomplete pairs")
    for engine, proof in enumerate(report["draft_proofs"]):
        rows = pairs[engine*len(groups):(engine+1)*len(groups)]
        require(proof["mode"] == "decode-graph" and proof["version"] == 3
                and proof["measured_steps"] == sum(r["counters"]["steps"] for r in rows),
                "Wrong draft proof")
        for i, (names, row) in enumerate(zip(groups, rows, strict=True)):
            require(row["engine"] == engine and row["mode"] == "decode-graph"
                    and row["workload"] == "+".join(names) and row["concurrency"] == clients
                    and row["generated"] == (row["lengths"][0] if clients == 1 else None),
                    "Wrong order or client count")
            for name, n, f, h in zip(names, row["lengths"], row["frames"], row["held_out"], strict=True):
                cap = catalog[name]["max_tokens"]
                require(h is catalog[name].get("held_out", False) and 1 < n <= cap
                        and (f["finish"] == "stop" or (f["finish"] == "length" and n == cap))
                        and outcomes.setdefault(name, (n, f)) == (n, f), "Changed holdout, length or frame")
            require(all(math.isfinite(row[a][m]) and row[a][m] > 0 for a in ARMS for m in METRICS),
                    "Invalid measurement")
            phase = proof["by_phase"][f"measured-{i}"]
            c = row["counters"]
            prefix_histogram(c["steps"], positions(row))
            require(phase["max_live_batch"] == clients and phase["verified_steps"] == c["steps"]
                    and c["verified"] == c["proposed"] == 7*c["steps"]
                    and phase["accepted"] == c["accepted"] == sum(positions(row))
                    and 0 <= loss(row) <= 7*clients, "Verification, prefix or terminal mismatch")
            if clients == 1:
                prefix_bounds(row["generated"]-1, c["steps"], positions(row), 7)
    return pairs


def loss(r):
    return r["counters"]["steps"] + r["counters"]["accepted"] - (sum(r["lengths"]) - r["concurrency"])


def emitted_bonus_bounds(row):
    """How often did all seven survive AND the bonus actually reach the client?"""
    hist = prefix_histogram(row["counters"]["steps"], positions(row))
    if not loss(row):
        return hist[7], hist[7]
    # A trimmed terminal always discards its last (extra) token. It may
    # have been either a bonus or a correction, depending on round order.
    choices = [hist[7] - (a == 7) for a, count in enumerate(hist) if count and a >= loss(row)]
    return min(choices), max(choices)


def observed(rows):
    clients, = {r["concurrency"] for r in rows}
    requests = len(rows)*clients
    tokens = sum(sum(r["lengths"]) for r in rows)
    post = tokens - requests
    steps = sum(r["counters"]["steps"] for r in rows)
    by_pos = [sum(col) for col in zip(*(positions(r) for r in rows))]
    stops = sum(f["finish"] == "stop" for r in rows for f in r["frames"])
    result = dict(clients=clients, pairs=len(rows), requests=requests, tokens=tokens,
                  stops=stops, capped=requests-stops, post_first=post, rounds=steps,
                  accepted=sum(by_pos), proposed=7*steps, accepted_by_position=by_pos,
                  survival=[n/steps for n in by_pos], accept_histogram=prefix_histogram(steps, by_pos),
                  terminal_loss=sum(map(loss, rows)), delivered_per_round=post/steps,
                  paired_total_speedup=median(r["none"]["total_s"]/r["dspark"]["total_s"] for r in rows))
    for a in ARMS:
        wall = sum(sum(r["lengths"])/r[a]["throughput_tps"] for r in rows)
        result[a] = dict(wall_s=wall, pooled_throughput_tps=tokens/wall,
                         medians={m: median(r[a][m] for r in rows) for m in METRICS})
        if clients == 1:
            duration = sum((r["generated"]-1)/r[a]["decode_tps"] for r in rows)
            result[a].update(decode_s=duration, pooled_decode_tps=post/duration)
    if clients == 1:
        trimmed = sum(loss(r) > 0 for r in rows)
        result.update(round_ms=1000*result["dspark"]["decode_s"]/steps,
                      trimmed_finals=trimmed, committed_extra=steps-trimmed,
                      committed_drafts=post-(steps-trimmed),
                      emitted_bonus_bounds=[sum(col) for col in zip(*(emitted_bonus_bounds(r) for r in rows))])
    return result


def estimates(cases, *, transferred=None):
    """Finite horizon sensitivity for C1 only. Costs include client-visible overhead."""
    post = sum(c["post_first"] for c in cases)
    decode = 1000 * sum(c["dspark"]["decode_s"] for c in cases)
    seven_ms = decode / sum(c["rounds"] for c in cases)
    wall = 1000 * sum(c["dspark"]["wall_s"] for c in cases)
    result = {}
    for policy in (*WIDTHS, "adaptive"):
        scenarios = {}
        for scale in (.8, 1., 1.2):
            counts = dict.fromkeys(WIDTHS, 0.)
            totals = dict.fromkeys(("terminal_loss", "accepted_before_trim", "emitted_bonus", "emitted_correction"), 0.)
            for c in cases:
                survival = [min(1., p * scale) for p in (transferred or c["survival"])]
                model = renewal(c["output"]-1, survival, policy)
                for k in counts:
                    counts[k] += model["rounds_by_width"][k]*c["requests"]
                for field in totals:
                    totals[field] += model[field]*c["requests"]
            n = sum(counts.values())
            require(math.isclose(n+totals["accepted_before_trim"]-totals["terminal_loss"], post),
                    "Renewal accounting")
            cost = {}
            for factor in (.6, .8, .9, 1., 1.1):
                # Only the short branches change cost in the adaptive model.
                ms = seven_ms * (counts[7] + factor * counts[3] if policy == "adaptive" else factor*n)
                cost[str(factor)] = dict(decode_tps=1000*post/ms, total_speedup=wall/(wall-decode+ms))
            scenarios[str(scale)] = dict(**totals, rounds=n, rounds_by_width=counts,
                                        delivered_per_round=post/n, break_even_ms=decode/n,
                                        cost_factors=cost)
            if policy == "adaptive" and counts[3]:
                scenarios[str(scale)]["break_even_short_ms"] = (decode - counts[7]*seven_ms)/counts[3]
        result[str(policy)] = scenarios
    return dict(observed_seven_ms=seven_ms, observed_rounds=sum(c["rounds"] for c in cases),
                observed_decode_ms=decode, estimates=result)


def analyze(root):
    catalog = {x["name"]: x for x in read(CATALOG)}
    require(len(catalog) == 12, "Wrong catalog")
    jobs, outcomes, starts = {}, {}, set()
    by_clients = {1: [], 2: []}
    for key in JOBS:
        run, repeats, clients = key
        report, record = checked_job(root, key, starts)
        pairs = checked_pairs(report, repeats, clients, catalog, outcomes)
        by_clients[clients].extend(pairs)
        jobs[f"{run}-r{repeats}-c{clients}"] = dict(record, measurements=observed(pairs))
    serial = by_clients[1]
    cases = {}
    for name, (n, frame) in outcomes.items():
        rows = [r for r in serial if r["workload"] == name]
        require(len({(r["counters"]["steps"], *positions(r)) for r in rows}) == 1,
                "Different per-request counts across serial repeats")
        bounds = {}
        for k in WIDTHS:
            intervals = [prefix_bounds(n-1, r["counters"]["steps"], positions(r), k) for r in rows]
            bounds[k] = [sum(col) for col in zip(*intervals)]
        cases[name] = dict(observed(rows), held_out=catalog[name].get("held_out", False),
                           output=n, cap=catalog[name]["max_tokens"], finish=frame["finish"],
                           observed_start_credit_bounds=bounds)
    # C2 reports batch totals only. Test against the matching C1 sums
    # without presuming those counters can be attributed to either client.
    for row in by_clients[2]:
        parts = [cases[k] for k in row["workload"].split("+")]
        require(row["counters"]["steps"] == sum(p["rounds"] // p["requests"] for p in parts)
                and positions(row) == [sum(p["accepted_by_position"][i] // p["requests"] for p in parts)
                                       for i in range(7)], "C2 counters differ from matching C1 totals")
    train = [c for c in cases.values() if not c["held_out"]]
    test = [c for c in cases.values() if c["held_out"]]
    splits = {"development": train, "held_out": test, "all": list(cases.values())}
    development = observed([r for r in serial if not r["held_out"][0]])
    scenarios = {key: estimates(value) for key, value in splits.items()}
    scenarios["held_out_using_development_survival"] = estimates(test, transferred=development["survival"])
    scenarios.update({k: estimates([v]) for k, v in cases.items() if v["held_out"]})
    return dict(source="historical device summaries, offline estimates only", site=SITE, native_plan=PLAN,
                inputs_sha256=INPUTS, answers_sha256=ANSWERS, catalog_sha256=sha(CATALOG),
                engines=len(starts), jobs=jobs, by_clients={k: observed(v) for k, v in by_clients.items()},
                serial_by_finish={k: observed([r for r in serial if r["frames"][0]["finish"] == k])
                                  for k in ("stop", "length")}, serial_by_case=cases, iid_model=scenarios)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve().is_relative_to(args.history.resolve()):
        parser.error("Choose a fresh result outside the evidence tree")
    data = analyze(args.history)
    save(args.output, data)
    print("SHA256", sha(args.output))
    for name, job in data["jobs"].items():
        m = job["measurements"]
        print(name, m["pairs"], "paired batches,", m["rounds"], "request rounds")
    print(json.dumps(data["by_clients"], indent=2))
    for key, model in data["iid_model"].items():
        print(key, "observed seven ms", round(model["observed_seven_ms"], 3),
              "estimated break-even ms", {k: round(v["1.0"]["break_even_ms"], 3)
                                          for k, v in model["estimates"].items()})


if __name__ == "__main__":
    main()
