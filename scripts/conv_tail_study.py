"""Paired BF16 Mini convolution checks. Run each site in a separate container."""
import argparse
from pathlib import Path
from statistics import median

from cdna2 import bench, serve, spec_bench, telemetry
from cdna2.io import digest, read, rows, save
from cdna2.models import MINI, checkpoint_check, model_shape, models
from scripts.dspark_pair import _wait_log_closed, inventory, require
from scripts.mi210 import long_cache

PHASES = ("4k-eager", "4k-graph", "256k")
LENGTHS = (511, 512, 513, 1024, 1025, 1024, 511)


def prompts():
    for i, size in enumerate(LENGTHS):
        yield [(11, 16, 22, 31)[j % 4] if j != 509 or i != 4 else 43 for j in range(size)]


def short(out, job):
    graph = job["phase"] == "4k-graph"
    trial = dict(runtime="plugin", checkpoint="/model", shape=model_shape(models()[MINI]),
                 tp=1, prefix_cache=False, api_validation=True, mode="decode-graph" if graph else "eager",
                 chunk_budget=512, max_seqs=1, conv_tail_study=job["arm"])
    with serve.serving(trial, out) as dispatch:
        config = serve.call("/server_info?config_format=json")["vllm_config"]
        cache = config["cache_config"]
        require(dispatch["method"] == "none" and cache["enable_prefix_caching"] is False
                and cache["block_size"] == 32 and config["scheduler_config"]["max_num_seqs"] == 1
                and config["scheduler_config"]["max_num_batched_tokens"] == 512
                and config["model_config"]["max_model_len"] == 4096, "Wrong short profile")
        log = out / "logs/server.log"
        offset = log.stat().st_size
        checks = []
        for i, prompt in enumerate(prompts()):
            r = serve.stream_request(prompt, 128, i, timeout=300)
            require(r["status"] == "pass" and r["output_tokens"] == 128, "Incomplete short request")
            checks.append(dict(prompt_tokens=len(prompt), prompt_sha256=digest(prompt), generated=128,
                               generated_sha256=digest(r["output_token_ids"]), raw_finish=r["finish_reason"],
                               passed=True, ttft_s=r["ttft_s"], tpot_s=r["tpot_s"]))
        if graph:
            spec_bench.drain_graph_stats()
        counts = serve.graph_counts(log.read_bytes()[offset:].decode(errors="replace"))
        save(out / "receipt.json", dict(admitted=True, checks=checks, full_graph_counts=counts,
                                        capacity=cache.get("kv_cache_size_tokens")))


def verify(root, job):
    out = root / "engine"
    require(read(root / "job.json") == job and job["arm"] in ("control", "tail")
            and job["phase"] in PHASES, "Changed convolution job")
    long_run = job["phase"] == "256k"
    worker = read(out / "worker-0.json")
    require(worker["site_sha256"] == job["build"] and worker["kv"] == "bfloat16"
            and worker["rocr"] == "0" and "MI210" in worker["device_name"] and not worker["fusion_enabled"]
            and worker.get("method", "none") == "none", "Wrong backend or device")
    markers = sorted(out.glob("conv-tail-*.json"))
    groups = [read(path) for path in markers]
    require(len(groups) == (6 if job["arm"] == "tail" else 0)
            and len({g["group"] for g in groups}) == len(groups)
            and all(g["prefix"] is long_run and g["block"] == 8 and g["null"] > 0
                    and (g["checkpoints"] > 0) == long_run and g["pages"] > g["null"] + g["checkpoints"]
                    for g in groups), "Missing or unexpected sparse allocation")
    record = read(out / "receipt.json")
    require(record.get("admitted") is True, "No capacity")
    checks = record["checks"]
    counts = record["full_graph_counts"]
    require(counts.get("1", 0) >= 2 if job["phase"] != "4k-eager" else not counts, "Unexpected graph dispatch")
    if long_run:
        timings = record["timings"]
        require(record["alignment"] == 32 and record["length"] == long_cache.CONTEXT
                and record["retention"] == 16384 and record["chunk_budget"] == job["budget"]
                and len(checks) == 4 and checks[-1]["token_match"] and len(timings) == 14
                and all(r["cached_tokens"] == r["expected_hits"] for r in checks + timings)
                and all(r["generated"] == 256 for r in timings), "Long replay mismatch")
        measured = [r for r in timings if r["phase"] == "measured"]
        require(len(measured) == 10, "Missing timed turns")
    else:
        require([r["prompt_sha256"] for r in checks] == [digest(x) for x in prompts()]
                and all(r["generated"] == 128 and r["raw_finish"] == "length" for r in checks)
                and all(checks[i]["generated_sha256"] == checks[j]["generated_sha256"]
                        for i, j in ((0, 6), (3, 5))), "Changed short inputs or recovery")
        measured, timings = checks[1:], []
    require(all(r["passed"] is True for r in timings + checks), "Incorrect retrieval or stream")
    semantic = [{key: r.get(key) for key in ("prompt_sha256", "generated_sha256", "generated",
                 "cached_tokens", "raw_finish", "eos", "malformed")} for r in timings + checks]
    samples = telemetry.summarize(rows(root / "hbm.jsonl"))
    require(len(samples) == 1 and samples[0]["sampled_peak_bytes"] > 0, "Missing device telemetry")
    return dict(job=job, signature=digest(semantic), streams=len(semantic), capacity=record["capacity"],
                peak_hbm_bytes=samples[0]["sampled_peak_bytes"], groups=groups, full_graph_counts=counts,
                medians={k: median(r[k] for r in measured) for k in ("ttft_s", "tpot_s")},
                first_ttft_s=(timings or checks)[0]["ttft_s"], evidence=inventory(root))


def compare(control, tail):
    require(control["job"]["arm"] == "control" and tail["job"]["arm"] == "tail"
            and control["job"]["build"] != tail["job"]["build"]
            and all(control["job"][k] == tail["job"][k] for k in ("phase", "budget"))
            and control["signature"] == tail["signature"], "Different inputs, stops, hits or greedy IDs")
    return dict(control=control, tail=tail, parity=True,
                tail_over_control={k: tail["medians"][k]/v for k, v in control["medians"].items()})


def device(root):
    job = read(root / "job.json")
    require(job["arm"] in ("control", "tail") and job["phase"] in PHASES
            and job["build"] == bench.build_identity()["build_sha256"]
            and not checkpoint_check(Path("/model"), hash_weights=True), "Wrong study site or model")
    with spec_bench.memory(root):
        if job["phase"] == "256k":
            long_cache.run(root / "engine", long_cache.CONTEXT, 16384, parity=True, timing=True,
                           budget=job["budget"], conv_tail_study=job["arm"])
        else:
            short(root / "engine", job)
    _wait_log_closed(root / "engine/logs/server.log")
    save(root / "result.json", verify(root, job))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--execute", action="store_true", required=True)
    cli.parse_args()
    device(Path("/results"))
