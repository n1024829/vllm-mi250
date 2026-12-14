"""Isolated graph decode capture. Compare with the uninstrumented fixed run on the host."""

import argparse
import json
from pathlib import Path

from cdna2 import bench, draft_evidence, dspark, dspark_proof, serve, spec_bench, telemetry
from cdna2.io import digest, read, rows, save, sha
from cdna2.models import MINI, checkpoint_check, model_shape, models
from cdna2.runtime import runtime
from scripts import dspark_device as device
from scripts.dspark_pair import require
from scripts.mi210 import decode_trace


def capture(method):
    checkpoint = Path("/model")
    require(not checkpoint_check(checkpoint, hash_weights=True), "Invalid Mini checkpoint")
    target = models()[MINI]
    trial = dict(checkpoint="/model", runtime="plugin", tp=1, mode="decode-graph", prefix_cache=False,
                 model=MINI, revision=target["revision"], shape=model_shape(target), image=runtime()["stock_image"],
                 method=method, draft_evidence_version=2, **bench.build_identity())
    if method == "dspark":
        dspark.verify_draft(Path("/mtp"))
        trial["mtp"] = "/mtp"
    # No speed result from this engine. The unprofiled five-block comparison
    # is the only source of the fixed benchmark's rates.
    spec_bench.measure(trial, Path("/capture/engine"), 0, 5, False, profile_decode=True)


def draft_steps(out, start, total, traced):
    proof = draft_evidence.verify_versioned(out, start, "decode-graph", 5, 3, total["steps"], 8, version=2)
    require(proof == read(out / "draft-verification.json"), "Changed profile draft proof")
    # The final prefill can propose a draft. Count only incoming verification
    # rows in decode. An already retired row used the GPU but earns no credit.
    returns = [e["slots"][0] for e in rows(out / dspark_proof.SCHEDULE)
               if e["phase"] == "measured-4" and e["returned"] and e["slots"][0]["verified"] == 7]
    workers = [w for w in rows(out / dspark_proof.WORKER)
               if w["phase"] == "measured-4" and w["slots"][0]["incoming"] == 7]
    accepted = [s["sampled"] - 1 for s in returns if not s["retired"]]
    dspark_proof._counters(traced, accepted, 1, traced["steps"], allow_zero=True)
    live = sum(w["replays"] for w, s in zip(workers, returns, strict=True) if not s["retired"])
    require(live == proof["by_phase"]["measured-4"]["serial/decode-graph"] > 0, "Missing live draft replay")
    return len(returns), dict(live_draft_replays=live, retired_slots=len(returns)-len(accepted),
                              proof_sha256=proof["proof_sha256"])


def analyse(out, trial, reference):
    """Rebuild the profile summary from raw worker, scheduler, stream and trace evidence."""
    method = trial["method"]
    draft = method == "dspark"
    width = 8 if draft else 1
    require(method in ("none", "dspark") and trial == read(out / "trial.json")
            and trial["mode"] == "decode-graph" and trial["tp"] == 1 and trial["prefix_cache"] is False
            and trial["draft_evidence_version"] == 2 and trial["checkpoint"] == "/model"
            and trial.get("mtp") == ("/mtp" if draft else None), "Wrong profiling arm")
    command = read(out / "server-command.json")
    require(command[:-2] == serve.serve_command(trial) and command[-2] == "--profiler-config"
            and json.loads(command[-1]) == dict(profiler="torch", torch_profiler_dir="/capture/engine/traces",
                ignore_frontend=True, torch_profiler_with_stack=False, torch_profiler_dump_cuda_time_total=False,
                torch_profiler_use_gzip=False), "Changed profiler command")
    dispatch = read(out / "dispatch.json")
    worker = read(out / "worker-0.json")
    require(dispatch["workers"] == [worker] and len(list(out.glob("worker-*.json"))) == 1
            and dispatch["method"] == worker["method"] == method and dispatch["engine"] == 0
            and dispatch["mode_requested"] == "decode-graph" and not dispatch["prefix_cache"]
            and dispatch["device_name"] == worker["device_name"] and "MI210" in worker["device_name"]
            and dispatch["build_sha256"] == worker["site_sha256"] == trial["build_sha256"]
            and worker["rank"] == 0 and worker["rocr"] == "0" and worker["fusion_enabled"] is False
            and worker["kv"] == "bfloat16" and worker["vllm"].split("+")[0] == runtime()["vllm"]
            and dispatch["start_id"], "Wrong profiling worker")
    spec_bench.verify_dispatch(out, method)
    requests = rows(out / "warmups.jsonl") + rows(out / "requests.jsonl")
    require(len(rows(out / "warmups.jsonl")) == 3 and len(requests) == 8, "Missing profile requests")
    for block, row in enumerate(requests, -3):
        require(bench.complete(row) and bench.valid_stream(row) and row["engine"] == 0 and row["block"] == block
                and all(row[key] == reference[key] for key in ("prompt_token_ids", "output_token_ids", "finish_reason")),
                "Changed profile request or greedy output")
    before, capture_start, after = [
        spec_bench.metrics((out / (name + ".prom")).read_text(encoding="utf-8"), draft)
        for name in ("before", "trace-before", "after")]
    total = spec_bench.delta(before, after, 5, draft)
    traced = spec_bench.delta(capture_start, after, 1, draft)
    require(total == read(out / "counters.json"), "Changed profiling counters")
    steps, details = draft_steps(out, dispatch["start_id"], total, traced) if draft else (127, {})
    graph, window = read(out / "graphs.json"), read(out / "capture.json")
    log = (out / "logs/server.log").read_bytes()
    start, offset = graph["log_offset"], window["log_offset"]
    require(0 <= start < offset < len(log) and window == dict(block=4, delay_iterations=3, log_offset=offset),
            "Wrong decode window")
    all_counts = serve.graph_counts(log[start:].decode(errors="replace"))
    minimum = total["steps"] if draft else 5 * 127
    require(dispatch["graph_replay_verified"] is True and dispatch["full_graph_counts"] == all_counts
            and graph == dict(target_width=width, full_counts=all_counts, log_offset=start, minimum=minimum)
            and all_counts.get(str(width), 0) >= minimum
            and serve.graph_counts(log[offset:].decode(errors="replace")) == {str(width): steps},
            "Missing or contaminated target FULL replay")
    hbm, = telemetry.summarize(rows(out / "hbm.jsonl"))
    require(hbm["samples"] > 0 and hbm["sampled_peak_bytes"] > 0, "Missing profiling HBM")
    trace = decode_trace.summarize(out, method, steps=steps, emitted=127)
    require(trace["synthetic"] is (trial["build_sha256"] == "synthetic"), "Wrong profile origin")
    if draft:
        require(trace["extra_launches"] >= details["live_draft_replays"], "Missing draft graph launches")
    return dict(method=method, mode="decode-graph", build_sha256=trial["build_sha256"], diagnostic=True,
                concurrency=1, input_tokens=1024, output_tokens=128, peak_hbm_bytes=hbm["sampled_peak_bytes"],
                target_replays=steps, counters=traced, trace=trace, **details)


def check_profile(base, name, method, site, mtp):
    controls = device.admission(base, site, mtp, require_v2=True)
    original = base / "graph" / (method + "-0")
    trial = read(original / "trial.json")
    out = base / name / "engine"
    require(trial["method"] == method and trial["build_sha256"] == site and site != "synthetic"
            and spec_bench.checked_recovery(out) == spec_bench.checked_recovery(original),
            "Profile does not match fixed graph run")
    worker = read(out / "worker-0.json")
    fixed = read(original / "worker-0.json")
    require(all(worker[k] == fixed[k] for k in ("model", "formats", "experts", "activation", "visits",
                                                "loop_passes", "vllm", "device_name")), "Changed profile backend")
    start = read(out / "dispatch.json")["start_id"]
    require(all(start != read(p)["start_id"] for p in (base / "graph").glob("*-*/dispatch.json")),
            "Reused benchmark engine")
    report = analyse(out, trial, rows(original / "requests.jsonl")[-1])
    result = out.parent / "result.json"
    save(result, dict(report, source="device", graph_sha256=controls["graph"]))
    return dict(report_sha256=sha(result), method=method, starts=[digest(start)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=("none", "dspark"))
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.execute:
        capture(args.method)
    else:
        print(json.dumps(dict(execute=False, method=args.method, mode="decode-graph", block=4,
                              input_tokens=1024, output_tokens=128, concurrency=1)))
