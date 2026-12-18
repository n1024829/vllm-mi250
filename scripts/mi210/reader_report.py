"""Fail closed on stale streams, dispatch gaps and synthetic or unmatched comparisons."""
from collections import Counter
import math
import re
from statistics import median

from cdna2 import dspark_observe as obs
from cdna2.io import digest, read, rows, sha
from scripts import mini_load as load
from scripts.dspark_pair import require
from scripts.mi210.chunk_report import intervals
from scripts.mi210.reader_sites import ARMS
from scripts.mini_study_driver import check_retrieval


def check_batch(batch, index, spec, prompts):
    kind, seed, ids = spec
    n = min(len(ids), 4)
    reqs = batch["requests"]
    require((batch["phase"], batch["kind"], batch["seed"], batch["indices"], batch["clients"]) ==
            (f"measured-{index}", kind, seed, ids, n) and n in (1, 4)
            and batch["expected_hits"] == 262144 and len(reqs) == len(ids)
            and [r["prompt"] for r in reqs] == prompts and len(set(prompts)) == len(ids)
            and all(re.fullmatch("[0-9a-f]{64}", r["output"]) and r["tokens"] == 256 and r["finish"] == "length"
                    and 0 < r["ttft"] < r["elapsed"] < math.inf and 0 < r["decode_tps"] < math.inf for r in reqs)
            and 0 < batch["aggregate_tps"] < math.inf, "Incomplete reader cohort")
    counters = batch["counters"]
    require(0 < counters["steps"] and counters["steps"]+counters["accepted"] >= 255*len(ids)
            and all(widths and max(widths) == n*8 and set(widths) <= {8, 16, 24, 32}
                    for widths in (batch["draft_widths"], batch["target_widths"])), "Missing joint verification")
    if kind in ("grouped", "refill"):
        stats = batch["load"]
        require(stats["clients"] == n and stats["requests"] == 16 and stats["output_tokens"] == 4096
                and math.isclose(stats["aggregate_tps"], batch["aggregate_tps"])
                and (kind == "refill") == ("refill_tps" in stats)
                and (kind != "refill" or 0 < stats["refill_tps"] < math.inf), "Wrong queue mode")


def clocks(directory, batches):
    def index(name, field):
        data = list(rows(directory/name))
        result = {r["owner"]: r[field] for r in data}
        require(len(result) == len(data), "Repeated admission clock")
        return result
    queue, admit = index("queue.jsonl", "queued"), index("admit.jsonl", "admitted")
    owners = {(s["phase"], x["prompt_sha256"]): x["owner_sha256"]
              for s in rows(directory/obs.SCHEDULE) if not s["returned"]
              for x in s["slots"] if x["admitted"] and x["prompt_tokens"] == 262176}
    hits = list(rows(directory/"cache-lookups.jsonl"))
    expected = [(f"measured-{i}", h, 262656) for i, h in enumerate([0, 262144, 262144, 262624, 262144], 3)]
    expected.extend((b["phase"], 262144, 262176) for b in batches for _ in b["requests"])
    require([(r["phase"], r["hit"], r["prompt"]) for r in hits] == expected and
            all(r["same_key"] is True and r["bound"] == r["prompt"]-1 and r["draft_groups"] > 0 for r in hits),
            "Wrong cache boundary or missing lookup")
    bindings = {(r["phase"], r["owner_sha256"]) for r in hits[5:]}
    require(len(owners) == len(queue) == len(hits)-5 and set(queue) == set(admit) == set(owners.values())
            and bindings == {(p, v) for (p, _), v in owners.items()}, "Unmatched queue, cache or admission")
    results = []
    for b in batches:
        phase = b["phase"]
        clocks = read(directory/(phase+"-clock.json"))
        start, end = min(c["start"] for c in clocks), max(c["end"] for c in clocks)
        require(end > start and math.isclose(256*len(clocks)/(end-start), b["aggregate_tps"]),
                "Unmatched wall time")
        if b["kind"] in ("grouped", "refill"):
            streams = [dict(c, completion_tokens=256, finish="length") for c in clocks]
            require(all(sum(k for _, k in c["timeline"]) == 256 and c["timeline"][0] == [c["first"], 1]
                        and c["timeline"][-1][0] == c["last"] for c in clocks)
                    and load.summarize(streams, 4, grouped=b["kind"] == "grouped") == b["load"],
                    "Changed queue timeline")
        else:
            require(max(c["first"] for c in clocks) < min(c["last"] for c in clocks), "Missing reader overlap")
        for r, c in zip(b["requests"], clocks, strict=True):
            owner = owners[phase, r["prompt"]]
            q, a = queue[owner], admit[owner]
            require(c["prompt"] == r["prompt"] and c["hits"] == 262144 and c["tokens"] == 256
                    and 0 < c["start"] <= q <= a < c["first"] < c["last"] <= c["end"] < math.inf
                    and math.isclose(c["first"]-c["start"], r["ttft"])
                    and math.isclose(c["end"]-c["start"], r["elapsed"])
                    and math.isclose(255/(c["last"]-c["first"]), r["decode_tps"]), "Bad reader clock")
            results.append(dict(phase=phase, prompt=c["prompt"], frontend=q-c["start"], queue=a-q,
                                admission_to_first=c["first"]-a))
    return results


def profile(events, arm, n):
    """Account for one target replay plus its proposal. No throughput inference."""
    require(arm in ARMS and n in (1, 4), "Unknown profile")
    gpu, cpu, sums, counts = [], [], Counter(), Counter()
    graphs = 0
    for e in events:
        if e.get("ph") != "X":
            continue
        cat = e.get("cat")
        if re.search(r"(?:hip|cuda)GraphLaunch", e.get("name", ""), re.I):
            graphs += 1
        if cat in ("cpu_op", "cuda_runtime", "hip_runtime") and e["dur"] > 0:
            cpu.append((e["ts"], e["ts"]+e["dur"]))
        if cat not in ("kernel", "gpu_memset", "gpu_memcpy"):
            continue
        name = e["name"]
        gpu.append((e["ts"], e["ts"]+e["dur"]))
        if "_reader_" in name:
            require("_reader_"+arm in name, "Wrong full reader")
            group = "full"
        elif "_split_combine_kernel" in name:
            group = "merge"
        elif "_rel_attention_kernel" in name:
            group = "local_or_draft"
        elif "_wide_mm" in name:
            group = "wide"
        elif "_packed_mm" in name:
            group = "packed"
        elif "_grouped_mm" in name:
            group = "grouped"
        elif re.search("memset|fill_kernel|zero_kernel", name, re.I):
            group = "fill"
        elif re.search("dspark|markov|draft", name, re.I):
            group = "draft"
        elif re.search("reject|gumbel|sampl|argmax", name, re.I):
            group = "sampling"
        elif re.search("gemm|linear|matvec|k_group|mm_kernel", name, re.I):
            group = "other_projection"
        else:
            group = "other"
        sums[group] += e["dur"]
        counts[group] += 1
    wide = arm == "wide" and n == 4
    require(graphs >= 2 and counts["full"] == (8 if n == 1 else 16) and counts["local_or_draft"] >= 40
            and counts["merge"] >= counts["full"]+40 and counts["wide"] == (88 if wide else 0)
            and counts["packed"] == (0 if wide else 88) and counts["grouped"] >= 8, "Missing decode dispatch")
    return dict(graphs=graphs, counts=dict(counts), summed_us=dict(sums), gpu=intervals(gpu), host=intervals(cpu))


def profiles(directory, arm):
    results = {}
    workers = list(rows(directory/obs.WORKER))
    require(sorted(p.name for p in directory.glob("*-trace.json")) ==
            ["measured-20-trace.json", "measured-21-trace.json"], "Unexpected trace set")
    for n, phase in ((1, "measured-20"), (4, "measured-21")):
        marker = read(directory/(phase+"-trace-step.json"))
        pure = [w for w in workers if w["phase"] == phase and len(w["slots"]) == n and
                all(s["width"] == 8 and s["computed"] >= s["prompt_tokens"] == 262176 for s in w["slots"])]
        require(len(pure) >= 5 and marker == dict(phase=phase, seq=pure[4]["seq"])
                and pure[4]["target"] == dict(mode="FULL", padded=8*n, replays=1)
                and pure[4]["replays"] == 1, "Unbound reader trace")
        path = directory/(phase+"-trace.json")
        results[str(n)] = dict(profile(read(path)["traceEvents"], arm, n), sha256=sha(path))
    return results


def fingerprints(directory):
    return {name: sha(directory/name) for name in (
        obs.SCHEDULE, obs.WORKER, "draft-calls.jsonl", "cache-lookups.jsonl", "queue.jsonl", "admit.jsonl",
        "mini-dspark.json", "worker-0.json", "verifier-dispatch.json", "joint.json", "draft.json",
        *(f"measured-{i}-clock.json" for i in range(8, 22)))}


def audited(out, plan, inputs):
    from scripts.mi210.reader_study import matrix, items_for
    from scripts.mini_study import INPUTS
    path = out/"reader.private.json"
    require(not (out/"failure.json").exists() and digest(inputs) == INPUTS and
            read(out/"receipt.json") == dict(sha256=sha(path), plan=digest(plan)), "Stale reader result")
    data = read(path)
    arm = data["arm"]
    directory = out/"server"
    require(data["diagnostic_only"] is True and data["plan"] == digest(plan)
            and data["evidence"] == fingerprints(directory)
            and data["warm_512"] == read(out/"warm-512.private.json")
            and data["site"] == plan["sites"][arm] and data["batches"] == list(rows(out/"batches.jsonl"))
            and data["retrieval"] == read(out/"retrieval.json") and 0 < data["peak"] <= 64*2**30
            and data["synthetic"] is (directory/"synthetic.json").exists(), "Wrong reader evidence")
    check_retrieval(data["retrieval"], 32)
    for i, (spec, b) in enumerate(zip(matrix(data["order"]), data["batches"], strict=True), 8):
        check_batch(b, i, spec, [digest(x["input_ids"]) for x in items_for(inputs, spec[2])])
    require(clocks(directory, data["batches"]) == data["clocks"] and profiles(directory, arm) == data["profiles"],
            "Stale clocks or profiles")
    return data


def compare(base, candidate):
    """Pair equal streams within one order. A second independent order is still required."""
    require(base["arm"] == "control" and candidate["arm"] in ARMS[1:] and base["plan"] == candidate["plan"]
            and base["order"] == candidate["order"] and base["synthetic"] is candidate["synthetic"] is False,
            "Unmatched or synthetic launch")
    for a, b in zip(base["retrieval"], candidate["retrieval"], strict=True):
        require(a["output"] == b["output"] and max(abs(x-y) for x, y in
                zip(a["scores"], b["scores"], strict=True)) < .10, "Retrieval changed")
    require(len(base["retrieval"]) == 4, "Missing retrieval")
    x, = base["warm_512"]["requests"]
    y, = candidate["warm_512"]["requests"]
    require(all(x[k] == y[k] for k in ("prompt", "output", "tokens", "finish")), "Changed warm output")
    result = {}
    for a, b in zip(base["batches"], candidate["batches"], strict=True):
        key = ("phase", "kind", "indices", "clients", "seed")
        require(all(a[k] == b[k] for k in key), "Unmatched experiment")
        group = f"{a['kind']}/{a['clients']}"
        for x, y in zip(a["requests"], b["requests"], strict=True):
            require(all(x[k] == y[k] for k in ("prompt", "output", "tokens", "finish")), "Changed reader output")
            if a["kind"] != "profile":
                for metric in ("decode_tps", "ttft", "elapsed"):
                    result.setdefault(group+"/"+metric, []).append(y[metric]/x[metric])
        if a["kind"] != "profile":
            result.setdefault(group+"/aggregate", []).append(b["aggregate_tps"]/a["aggregate_tps"])
        if a["kind"] == "refill":
            result[group+"/refill_tps"] = [b["load"]["refill_tps"]/a["load"]["refill_tps"]]
    require(len(result) == 17, "Missing matched comparisons")
    return {k: dict(median=median(v), ratios=v) for k, v in result.items()}


def summarize(data):
    """Keep launch, request and verifier denominators separate. Exclude profiler traffic."""
    require(data["synthetic"] is False, "Cannot report synthetic performance")
    result = dict(arm=data["arm"], order=data["order"], peak_gib=data["peak"]/2**30, groups={})
    for kind, n in (("matched", 1), ("matched", 4), ("grouped", 4), ("refill", 4)):
        batches = [b for b in data["batches"] if (b["kind"], b["clients"]) == (kind, n)]
        requests = [r for b in batches for r in b["requests"]]
        times = [r for r in data["clocks"] if r["phase"] in {b["phase"] for b in batches}]
        steps = sum(b["counters"]["steps"] for b in batches)
        group = dict(requests=len(requests), aggregate=median(b["aggregate_tps"] for b in batches),
                     emitted_per_step=255*len(requests)/steps,
                     target_rows=dict(Counter(str(w) for b in batches for w in b["target_widths"])),
                     accepted_by_position=[sum(b["counters"][f"pos{i}"] for b in batches) for i in range(7)])
        for records, keys in ((requests, ("decode_tps", "ttft", "elapsed")),
                              (times, ("frontend", "queue", "admission_to_first"))):
            for key in keys:
                group[key] = load.distribution(r[key] for r in records)
        group["slowest_tps"] = min(r["decode_tps"] for r in requests)
        if kind == "refill":
            stats = batches[0]["load"]
            group.update({k: stats[k] for k in ("refill_s", "refill_tps", "inflight_fraction", "refill_decode_fraction")})
        result["groups"][f"{kind}/{n}"] = group
    return result


def screen(ratios):
    """Proposed diagnostic screen for one launch pair. Never a production decision."""
    def value(key):
        return ratios[key]["median"]
    return (value("matched/4/decode_tps") >= 1.05 and value("refill/4/refill_tps") >= 1.05
            and all(value(group+"/decode_tps") >= .95 and value(group+"/aggregate") >= .95
                    and value(group+"/elapsed") <= 1.05 and value(group+"/ttft") <= 1.05
                    for group in ("matched/1", "matched/4", "grouped/4", "refill/4")))


def review(launches):
    """Supply a control, a matched pair or the two pairs in ABBA order."""
    require(len(launches) in (1, 2, 4) and launches[0]["arm"] == "control" and launches[0]["order"] == 0,
            "Start with order-zero control")
    result = dict(launches=[summarize(x) for x in launches], pairs=[], repeat_warranted=False,
                  eligible_for_clean_confirmation=False)
    if len(launches) >= 2:
        first = compare(*launches[:2])
        result["pairs"].append(first)
        result["repeat_warranted"] = screen(first)
    if len(launches) == 4:
        require(launches[2]["order"] == 1 and launches[1]["arm"] == launches[2]["arm"]
                and launches[0]["plan"] == launches[3]["plan"], "Unbalanced launches")
        second = compare(launches[3], launches[2])
        result["pairs"].append(second)
        result["eligible_for_clean_confirmation"] = screen(first) and screen(second)
    return result
