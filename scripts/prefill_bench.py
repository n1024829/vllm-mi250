"""CPU rehearsal and evidence checks for a separate, explicitly admitted MI210 experiment."""
import argparse
from collections import Counter
import math
from pathlib import Path
import random
import re
from statistics import median
import sys
from unittest.mock import patch

from cdna2 import bench, isolation, profile, qualification, serve
from cdna2.io import read, rows, save, sha
from cdna2.models import ROOT
import fusion_bench as gates
from prefill_stage import verify

sys.path.insert(0, str(ROOT / "tests"))
from inkling_helpers import prefill_device as job

require = job.require
ORDER = (("control", 0), ("pair", 0), ("pair", 1), ("control", 1))


def check_components(record, identity):
    device = record["device"]
    require(record["site"] == identity and not record.get("synthetic") and record["job"] == "components"
            and "MI210" in device["name"] and device["arch"] == "gfx90a", "wrong component probe")
    expected = [(n, layer) for n in (512, 511, 256) for layer in (0, 20)]
    for row, case in zip(record["results"], expected, strict=True):
        require((row["tokens"], row["layer"]) == case and row["exact"] is True
                and row["isolated"] is True and row["changed_replay"] is True
                and set(row["stages"]) == {"w13", "activation", "w2", "result"}
                and len(row["initial"]) == len(row["changed"]) == 3
                and all(a != b for a, b in zip(row["initial"], row["changed"]))
                and all(re.fullmatch("[0-9a-f]{64}", h)
                        for h in [*row["initial"], *row["changed"], *row["stages"].values()])
                and set(row["samples_ms"]) == {"control", "candidate"}
                and all(len(x) == job.SAMPLES and all(0 < t < math.inf for t in x)
                        for x in row["samples_ms"].values()), "missing component equality or timings")


def trace(data, arm):
    require((data["input_tokens"], data["output_tokens"], data["repeats"]) == (1024, 128, 5), "trace shape")
    for phase, steps, tokens, replay in (("prefill", 2, 512, 0), ("decode", 127, 1, 1)):
        record = data["phases"][phase]
        require(record["graph_launches"] == record["scheduled_replays"] == steps*replay
                and record["scheduled_steps"] == [dict(tokens=tokens, launches=replay)] * steps,
                "wrong chunks or graph replay")
        paired = phase == "prefill" and arm == "pair"
        calls = Counter()
        for r in record["kernels"]:
            calls[r["name"].removesuffix(".kd")] += r["calls"]
        expected = dict(_quantize_rows=2, _grouped_mm=0 if paired else 2,
                        _pair_plan=int(paired), _paired_mm=2 if paired else 0)
        for name, count in expected.items():
            require(calls[name] == count * steps * 48, "missing or extra launches " + name)


def prerequisites(root, sites, reference):
    check_components(read(root / "pair/components/receipt.json"), sites["pair"])
    reviewed = qualification.oracle.reviewed(read(reference))
    profiles = []
    for arm, identity in sites.items():
        base = root / arm
        require((base / "gates-completed").is_file() and not (base / "SYNTHETIC").exists(), "missing gates")
        for tier in gates.TIER_FILES:
            gates.junit(base / f"{tier}.xml", tier)
        for mode in gates.MODES:
            folder = base / mode
            gates.junit(folder / "model.xml")
            for cache in (False, True):
                p, = folder.glob(f"mini-tp1-cache{int(cache)}-*")
                # Both arms have fusion disabled. Worker validation also checks the site hash.
                d = gates.worker(p, "control", identity, mode, cache)
                if not cache:
                    scores, short = read(p / "reference.json"), read(p / "short.json")
                    require(qualification.short(short) and short["mode"] == mode
                            and short["build_sha256"] == identity and short["device"] == d["device_name"]
                            and scores["scores_sha256"] == sha(reference)
                            and qualification.scores(reviewed, scores["checks"]), "ordinary Mini accuracy")
        p = base / "profile"
        d = gates.worker(p, "control", identity, traced=True)
        require(d["full_graph_counts"]["1"] >= 7*127 and read(p / "config.json")["build_sha256"] == identity,
                "wrong profile site or replay")
        trace(profile.analyse(p), arm)
        profiles.append([(r["prompt_id"], r["prompt_token_ids"], r["output_token_ids"])
                         for r in rows(p / "profile-requests.jsonl")])
    require(profiles[0] == profiles[1], "mismatched profile IDs")


def check_isolation(evidence, engine):
    greedy = ["A-vs-AB", "A-vs-BA"]
    if engine:
        greedy.insert(0, "A-first-vs-after-B")
    require([r["case"] for r in evidence[:len(greedy)]] == greedy
            and all(r["verdict"] == "pass" and r["engine"] == engine and r["position"] is None
                    and 0 <= r["max_difference"] < r["tolerance"] == .10 for r in evidence), "failed isolation")
    expected = [(rep, list(geometry), f"{a}-{b}-slot{i}") for rep in range(3)
                for geometry in isolation.GEOMETRIES
                for a, b, i in (*isolation.PAIRS, ("A", "AA", 0), ("B", "BB", 0))]
    require([(r["repetition"], r["geometry"], r["case"]) for r in evidence[len(greedy):]] == expected,
            "missing full isolation matrix")


def streams(data, engine, seed):
    require(seed and len(seed) <= 511, "missing prompt")
    seen = {}
    previous = 0
    for row, (ids, length, block, name) in zip(data, job.requests(engine, seed), strict=True):
        require((row["engine"], row["block"], row["prompt_id"]) == (engine, block, name)
                and previous <= row["start"], "wrong stream order")
        previous = row["end"]
        server = job.validate(row, ids, length)
        output = row["output_token_ids"]
        require(seen.setdefault(len(ids), output) == output, "unstable greedy stream")
        yield (engine, len(ids), block), (ids, output), (row["ttft_s"], server, row["tpot_s"])


def compare(starts):
    paired = {}
    held = {}
    for (arm, index), (seed, data) in zip(ORDER, starts, strict=True):
        require(held.setdefault(index, seed) == seed, "mismatched tokenization")
        for key, ids, values in streams(data, index, seed):
            match, sample = paired.setdefault(key, (ids, {}))
            require(match == ids, "different prompt or output IDs")
            sample[arm] = values
    require(held[0] != held[1], "missing held-out text")
    rng = random.Random(71)
    results = {}
    for n, length in job.WORK:
        samples = [p for (_, count, b), (_, p) in paired.items() if count == n and b >= 0]
        require(len(samples) == 10, "missing streams")
        rates = {}
        for arm in ("control", "pair"):
            ttft, server, tpot = zip(*(p[arm] for p in samples))
            rates[arm] = dict(ttft_ms=median(ttft)*1000, server_ms=median(server)*1000,
                              input_tps=n/median(ttft), server_tps=n/median(server),
                              decode_tps=median(1/t for t in tpot))
        ratios = [p["control"][0] / p["pair"][0] for p in samples]
        boot = sorted(median(rng.choices(ratios, k=10)) for _ in range(2000))
        results[n] = dict(**rates, paired_speedup=median(ratios), lower95=boot[49],
                          upper95=boot[1949], generated=length)
    return results


def telemetry(samples, data, last):
    require(len(samples) >= 2 and data and last < samples[0]["clock"] <= data[0]["start"]
            and data[-1]["end"] <= samples[-1]["clock"]
            and all(0 < b["clock"] - a["clock"] <= 3 for a, b in zip(samples, samples[1:]))
            and not any(s.get("synthetic") for s in samples + data), "engine order or memory coverage")
    return samples[-1]["clock"]


def review(root, sites, bus):
    require(re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", bus), "select reviewed MI210 BDF")
    starts, uuids, last, devices = [], set(), 0, set()
    for arm, index in ORDER:
        base = root / arm
        p = base / f"start{index}"
        d = gates.worker(p, "control", sites[arm])
        devices.add(d["device_name"])
        cfg = read(p / "config.json")
        require(cfg["build_sha256"] == d["build_sha256"] == sites[arm] and d["engine"] == index
                and cfg["chunk_budget"] == 512 and cfg["prefix_cache"] is False
                and serve.serve_command(cfg) == read(p / "server-command.json")
                and not d.get("synthetic") and not d["workers"][0].get("synthetic")
                and d["start_id"] and d["start_id"] not in uuids, "wrong timing site, flags or engine")
        uuids.add(d["start_id"])
        counts = serve.graph_counts((p / "logs/server.log").read_bytes()[d["log_offset"]:].decode(errors="replace"))
        require(counts.get("1", 0) >= d["full_graph_counts"]["1"] >= 8*sum(m-1 for _, m in job.WORK),
                "insufficient decode replay")
        check_isolation(rows(p / "accuracy.jsonl"), index)
        data = rows(p / "streams.jsonl")
        hbm = rows(base / f"hbm-{index}.jsonl")
        last = telemetry(hbm, data, last)
        starts.append((read(p / "seed.json"), data))
    require(len(devices) == 1, "device changed")
    results = compare(starts)
    peaks = {arm: gates.peaks(root / arm, bus) for arm in sites}
    decode = results[1024]
    stable = (decode["pair"]["decode_tps"] >= decode["control"]["decode_tps"]
              and peaks["pair"] <= peaks["control"] * 1.05)
    faster = all(results[n]["lower95"] > 1 and results[n]["paired_speedup"] >= 1.05 for n in (1024, 3840))
    return dict(qualified=False, eligible_for_review=stable and faster, sampled_peak_bytes=peaks,
                targets={str(t): all(results[n]["pair"]["input_tps"] >= t for n in (1024, 3840))
                         for t in (3000, 5000)}, timings=results)


def rehearse(dest, sites):
    dest.mkdir(parents=True)
    save(dest / "SYNTHETIC", dict(sites=sites, device_execution=False))
    starts = []
    for arm, engine in ORDER:
        p = dest / arm / f"start{engine}"
        p.mkdir(parents=True)
        seed = [engine + 1, 7, 9]
        values = dict(request_prefill_time_count=0, request_prefill_time_sum=0,
                      local_compute=0, local_cache_hit=0, external_kv_transfer=0)

        def fake(ids, length, name):
            t = values["request_prefill_time_count"] * 10 + 1
            values["request_prefill_time_count"] += 1
            values["request_prefill_time_sum"] += 0.5
            values["local_compute"] += len(ids)
            return dict(synthetic=True, prompt_id=name, prompt_token_ids=ids, input_tokens=len(ids),
                        output_token_ids=[engine+2]*length, output_tokens=length, status="pass", error=None,
                        done=True, finish_reason="length", first_event_tokens=1, token_events=length,
                        start=t, first=t+1, last=t+2, end=t+2.1, ttft_s=1, tpot_s=1/(length-1))

        with patch.object(job, "snapshot", values.copy), patch.object(serve, "stream_request", fake):
            job.measure(p, engine, seed)
        starts.append((seed, rows(p / "streams.jsonl")))
    summary = compare(starts)
    require(all(s["paired_speedup"] == 1 for s in summary.values()), "false synthetic gain")
    negative = []
    data = starts[1][1]
    for field, bad in (("done", False), ("output_token_ids", [999]*8), ("input_tokens", 513),
                       ("after", dict(data[0]["after"], local_cache_hit=1)), ("ttft_s", .1)):
        old, data[0][field] = data[0][field], bad
        try:
            compare(starts)
        except ValueError:
            negative.append(field)
        else:
            raise ValueError("undetected mutation " + field)
        finally:
            data[0][field] = old
    return dict(synthetic=True, device_execution=False, order=ORDER, streams=sum(len(d) for _, d in starts),
                lengths=list(summary), faults_rejected=negative, sites=sites)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("builds", type=Path)
    parser.add_argument("action", choices=("dry", "bind", "check", "components", "prerequisites", "review"))
    parser.add_argument("root", type=Path)
    parser.add_argument("reference", nargs="?", type=Path)
    parser.add_argument("--bus")
    args = parser.parse_args()
    sites = verify(args.builds)
    root = args.root
    if args.action == "dry":
        result = rehearse(root, sites)
        save(root / "summary.json", result)
        print(result)
        return
    require(args.reference and not (root / "SYNTHETIC").exists(), "expected independent live evidence")
    bound = gates.binding("pair", sites.values(), args.reference)
    for name in ("prefill_stage.py", "prefill_bench.py", "prefill-hardware.sh", "runtime.sh"):
        bound["sources"]["scripts/" + name] = sha(ROOT / "scripts" / name)
    if args.action == "bind":
        root.mkdir(parents=True)
        save(root / "binding.json", bound)
    gates.check_binding(root / "binding.json", bound)
    if args.action == "components":
        check_components(read(root / "pair/components/receipt.json"), sites["pair"])
    if args.action in ("prerequisites", "review"):
        prerequisites(root, sites, args.reference)
    if args.action == "review":
        print(review(root, sites, args.bus or ""))


if __name__ == "__main__":
    main()
