"""Fail closed on missing target dispatch, trace coverage or reader joins."""
from collections import Counter
import math
import re
from statistics import median

from cdna2.io import digest, read, rows, sha
from scripts.dspark_pair import require
from scripts.mi210.chunk_sites import ARMS

LENGTHS = (256, 511, 512, 513, 768, 1024, 3840, 4096)
WINDOWS = (0, 32*4096, 63*4096)


def matrix(order, profile=False):
    require(order in (0, 1), "Invalid order")
    return [(i, n) for _ in range(1 if profile else 2) for i in range(1 if profile else 3)
            for n in LENGTHS[::1-2*order]]


def expected(arm, width):
    enabled = width in ARMS[arm]
    counts = Counter()
    for nv, visits in ((True, 44), (False, 4)):
        kernel = "_grouped_mm"
        if enabled:
            kernel = "_prefill_next" if width == 256 and nv else "_paired_mm"
        if kernel == "_paired_mm":
            counts[width*8, 0, False, "_pair_plan"] += visits
        for repeat in (8, 1):
            counts[width*8, repeat, nv, kernel] = visits
    return counts


def intervals(spans):
    spans = sorted(spans)
    require(spans, "No intervals")
    right = spans[0][0]
    busy = 0
    for start, end in spans:
        require(math.isfinite(start) and start < end < math.inf, "Bad trace interval")
        busy += max(0, end-max(right, start))
        right = max(end, right)
    return dict(busy_us=busy, gap_us=right-spans[0][0]-busy,
                overlap_us=sum(b-a for a, b in spans)-busy)


def profile(events, calls):
    """Ordered single-stream expert launches. Other projection attribution is name based."""
    gpu, cpu = [], []
    for e in events:
        if e.get("ph") != "X":
            continue
        cat = e.get("cat")
        if cat == "kernel":
            gpu.append((e["ts"], e["ts"]+e["dur"], e["name"], e.get("args", {}).get("stream")))
        elif cat in ("cpu_op", "cuda_runtime", "hip_runtime") and e["dur"] > 0:
            cpu.append((e["ts"], e["ts"]+e["dur"]))
    totals = Counter()
    streams = set()
    index = 0
    for start, end, name, stream in sorted(gpu):
        match = re.search(r"_pair_plan|_grouped_mm|_paired_mm|_prefill_next|_packed_mm", name)
        if match:
            require(index < len(calls) and calls[index][3] == match[0], "Missing or wrong kernel")
            _, repeat, nv, _ = calls[index]
            group = "planner" if not repeat else ("nv/" if nv else "mx/")+("w13" if repeat == 8 else "w2")
            streams.add(stream)
            index += 1
        elif re.search("attention|attn|paged_decode|flash_fwd", name, re.I):
            group = "attention"
        elif re.search("gemm|linear|matvec|k_group|mm_kernel", name, re.I):
            group = "other_projection"
        else:
            group = "other"
        totals[group] += end-start
    require(index == len(calls) and index and len(streams) == 1 and None not in streams
            and totals["attention"] > 0 and totals["other_projection"] > 0, "Incomplete trace")
    return dict(summed_us=dict(totals), gpu=intervals((a, b) for a, b, *_ in gpu), host=intervals(cpu))


def chunks(directory, phase, arm, length, mode):
    long = mode == "long"
    budget = 4096 if long else 512
    records = [r for r in rows(directory/"chunks.jsonl") if r["phase"] == phase]
    reports = []
    for pos, record in zip(range(0, length, budget), records, strict=True):
        width = min(length-pos, budget)
        capture = pos in WINDOWS if long else mode == "profile"
        calls = record["calls"]
        require((record["length"], record["width"], record["pos"]) == (length, width, pos)
                and record["end"] > record["start"] and record["captured"] is capture
                and Counter(map(tuple, calls)) == expected(arm, width), "Chunk geometry or dispatch mismatch")
        item = dict(pos=pos, width=width, host_s=record["end"]-record["start"],
                    dispatch=dict(Counter(f"{k}/{repeat}/{int(nv)}" for _, repeat, nv, k in calls)))
        path = directory/f"chunk-{phase}-{pos}.json"
        require(path.is_file() == capture, "Missing or unexpected trace")
        if capture:
            item["profile"] = profile(read(path)["traceEvents"], calls)
        reports.append(item)
    return reports


def readers(directory, batches):
    def index(name, field):
        data = list(rows(directory/name))
        result = {r["prompt"]: r[field] for r in data}
        require(len(result) == len(data) == 10, "Missing or duplicate reader")
        return result
    queued, admitted = index("queue.jsonl", "queued"), index("admit.jsonl", "admitted")
    seen, report = set(), []
    for (seed, n), batch in zip(((s, n) for s in (121705, 121706) for n in (1, 4)), batches, strict=True):
        clocks = read(directory/(batch["phase"]+"-clock.json"))
        require((batch["seed"], batch["clients"], len(clocks)) == (seed, n, n) and
                max(c["first"] for c in clocks) < min(c["last"] for c in clocks), "Reader overlap")
        for c, req in zip(clocks, batch["requests"], strict=True):
            key = c["prompt"]
            q, a = queued[key], admitted[key]
            require(key not in seen and key == req["prompt"] and c["hits"] == 262144
                    and c["tokens"] == 256 and 0 < c["start"] <= q <= a < c["first"] < c["last"] <= c["end"]
                    and math.isclose(c["first"]-c["start"], req["ttft"])
                    and math.isclose(255/(c["last"]-c["first"]), req["decode_tps"]), "Bad reader timing or hit")
            seen.add(key)
            report.append(dict(seed=seed, clients=n, frontend_s=q-c["start"], queue_s=a-q,
                               admission_s=a-c["start"], after_admission_s=c["first"]-a,
                               ttft_s=req["ttft"], decode_tps=req["decode_tps"]))
    return report


def audited(directory, plan, inputs):
    path = directory/"probe.private.json"
    receipt = read(directory/"receipt.json")
    require(not (directory/"failure.json").exists() and sha(path) == receipt["sha256"], "Changed probe")
    data = read(path)
    arm = data["arm"]
    require(data["site"] == plan["sites"][arm] and data["plan"] == digest(plan)
            and data["profile"] is receipt["profile"] and data["graphs"]
            and digest(inputs) == plan["base"]["policy"]["input_sha256"], "Changed site or workload")
    for j, ((index, length), sample) in enumerate(zip(matrix(data["order"], data["profile"]),
                                                     data["samples"], strict=True), 8):
        ids = inputs["history"][index*4096:index*4096+length]
        phase = f"measured-{j}"
        stream, = read(directory/(phase+".private.json"))
        require(ids == stream["prompt_token_ids"] and sample["proof"]["prompt"] == digest(ids)
                and sample["proof"]["output"] == digest(stream["output_token_ids"])
                and len(stream["output_token_ids"]) == 32 and stream["finish"] == "length"
                and sample["chunks"] == chunks(directory, phase, arm, length,
                                               "profile" if data["profile"] else "timing"), "Stale phase")
    return data


def compare(launches):
    require(set(launches) == set(ARMS), "Need four arms")
    first = launches["control"]
    specs = matrix(first["order"], first["profile"])
    controls = first["samples"]
    values = {}
    for arm, report in launches.items():
        require(report["arm"] == arm and report["profile"] is first["profile"]
                and report["order"] == first["order"] and report["plan"] == first["plan"]
                and 0 < report["peak_hbm_bytes"] <= 64*2**30, "Unmatched launch")
        for spec, base, r in zip(specs, controls, report["samples"], strict=True):
            require(tuple(r["spec"]) == spec and r["proof"] == base["proof"] and r["proof"]["tokens"] == 32
                    and r["proof"]["finish"] == "length" and r["proof"]["output"] and r["proof"]["prompt"],
                    "Prompt or output divergence")
            n = spec[1]
            require(len(r["chunks"]) == (n+511)//512, "Missing dispatch")
            for j, chunk in enumerate(r["chunks"]):
                w = min(n-j*512, 512)
                require(chunk["pos"] == j*512 and chunk["width"] == w
                        and ("profile" in chunk) == first["profile"]
                        and chunk["dispatch"] == {f"{k}/{rep}/{int(nv)}": count
                            for (_, rep, nv, k), count in expected(arm, w).items()}, "Wrong dispatch")
            if not first["profile"]:
                for key in ("ttft", "server", "decode"):
                    require(0 < r[key] < math.inf, "Bad timings")
                    values.setdefault(f"{arm}/{n}/{key}", []).append(r[key]/base[key])
    for n in LENGTHS:
        require(len({r["proof"]["prompt"] for r in controls if r["spec"][1] == n})
                == (1 if first["profile"] else 3), "Unmatched prompt count")
    return {k: median(v) for k, v in values.items()}


def effects(launches):
    """Isolate the interaction in seconds per matched prompt, then reduce."""
    ratios = compare(launches)
    require(not launches["control"]["profile"], "Profiles cannot enter timing")
    groups = {}
    for control, full, tail, both in zip(*(launches[a]["samples"] for a in ARMS), strict=True):
        length = control["spec"][1]
        for metric in ("server", "ttft"):
            c, f, t, b = (x[metric] for x in (control, full, tail, both))
            groups.setdefault(f"{length}/{metric}", []).append([f-c, t-c, b-f-t+c])
    return dict(ratios=ratios, effects_s={k: dict(zip(("only512", "only256", "interaction"),
                map(median, zip(*v)))) for k, v in groups.items()})
