"""Opt-in follow-up inside a future supervised MI210 container. Dry by default."""

import argparse
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest.mock import patch

from cdna2 import bench, draft_evidence, dspark, serve, spec_bench
from cdna2.io import append, digest, read, rows, save, sha
from cdna2.models import checkpoint_check
from cdna2.runtime import check_version, runtime
from scripts import dspark_pair as pair
from scripts.dspark_pair import require

PREREQUISITES = (
    "runtime_cpu", "register", "gpu", "witness", "architecture", "reasoning", "chunked",
    "trace-eager", "trace-eager-check", "trace-graph", "trace-graph-check", "trace-unsplit",
    "trace-unsplit-check", "model-eager", "model-decode-graph", "smoke", "eager", "graph",
)
# Private token file produced by scripts.dspark_workloads on the pinned desktop inputs.
INPUT_SHA = pair.INPUT_SHA


def verify_smoke(path, report):
    """verify_complete covers timed pairs only. Recheck the short gate separately."""
    plan = report["plan"]
    require(report["mode"] == "eager" and report["paired_decode_speedup"] is None
            and report["first_divergences"] == [] and plan["warmups"] == 0
            and plan["prompts"] == list(bench.PROMPTS)
            and (plan["input_tokens"], plan["output_tokens"]) == (1024, 128), "Wrong smoke controls")
    control = path / "none-0"
    reference = rows(control / "requests.jsonl")
    for arm in ("none", "dspark"):
        out = path / f"{arm}-0"
        spec = arm == "dspark"
        spec_bench.verify_dispatch(out, arm)
        trial = read(out / "trial.json")
        dispatch = read(out / "dispatch.json")
        require(dispatch["method"] == trial["method"] == arm and trial["tp"] == 1
                and trial.get("draft_evidence_version", 1) == plan.get("draft_evidence_version", 1)
                and trial["build_sha256"] == dispatch["build_sha256"] == plan["build"]
                and dispatch["workers"] == [read(out / "worker-0.json")]
                and trial["mode"] == dispatch["mode_requested"] == "eager"
                and not trial["prefix_cache"] and not dispatch["prefix_cache"]
                and read(out / "server-command.json") == serve.serve_command(trial), "Smoke deployment")
        request, = rows(out / "requests.jsonl")
        require((request["engine"], request["block"]) == (0, 0)
                and len(request["prompt_token_ids"]) == 1024 and len(request["output_token_ids"]) == 128
                and spec_bench.compare(reference, [request])["greedy_parity"]
                and spec_bench.checked_recovery(out) == spec_bench.checked_recovery(control), "Smoke parity")
        before, after = (spec_bench.metrics((out / f"{phase}.prom").read_text(), spec)
                         for phase in ("before", "after"))
        counters = spec_bench.delta(before, after, 1, spec)
        require(counters == read(out / "counters.json") == report[arm]["counters"], "Smoke counters")
        if spec:
            check = draft_evidence.verify_versioned(out, dispatch["start_id"], "eager", 1, 0, counters["steps"], 8,
                                                    version=plan.get("draft_evidence_version", 1))
            require(check == read(out / "draft-verification.json"), "Smoke draft dispatch")


def verify_reasoning(base, detail):
    """Recheck the original controls and the evidence for the selected queue."""
    from inkling_helpers import mini_probe

    receipt_path = base / mini_probe.DIRECTORY / "receipt.json"
    receipt = read(receipt_path)
    if "budgets" in receipt:
        require(receipt["scores"] == [] and "cutoffs" not in receipt, "Mixed reasoning plans")
        details = mini_probe.verify(receipt, [], False)
        mini_probe.verify_budgets(receipt_path.parent, receipt)
    else:
        details = mini_probe.verify(receipt, list(mini_probe.ARMS), True)
    require(detail == dict(details, calls_sha256=sha(receipt_path)), "Reasoning evidence changed")
    return digest(receipt)


def admission(base, build, lock, *, require_v2=False):
    """Replay historical reports at their recorded version. New runs require v2."""
    state = read(base / "status.json")
    for job in PREREQUISITES:
        row = state.get(job, {})
        require(row.get("state") == "pass" and type(row.get("code")) is int and row["code"] == 0,
                f"Blocked by {job}")
    reasoning = verify_reasoning(base, state["reasoning"]["detail"])
    require(state["eager"]["report"] == sha(base / "eager/result.json"), "Eager receipt changed")
    reports = {}
    for name in ("smoke", "eager", "graph"):
        path = base / name
        report = read(path / "result.json")
        cfg = report["plan"]
        require((not require_v2 or cfg.get("draft_evidence_version") == 2) and cfg["build"] == build
                and cfg["locks"] == {"dspark": lock}
                and cfg["revision"] == dspark.REVISION and cfg["image"] == runtime()["stock_image"]
                and cfg["methods"] == ["none", "dspark"] and cfg["smoke"] == (name == "smoke")
                and (cfg["blocks"], cfg["warmups"]) == ((1, 0) if name == "smoke" else (5, 3))
                and (cfg["input_tokens"], cfg["output_tokens"]) == (1024, 128)
                and report["gates_passed"] is True and report["greedy_parity"] is True
                and report["dspark"]["accepted_per_step"] > 0
                and report["evidence"] == spec_bench.evidence(path), "Missing original paired gate")
        if name == "smoke":
            verify_smoke(path, report)
        else:
            graph = name == "graph"
            spec_bench.verify_complete(path, report, cfg, "decode-graph" if graph else "eager",
                                       base / "eager" if graph else None)
        reports[name] = sha(path / "result.json")
    # The supervisor adds an entry after every native job. Bind only the
    # fixed gate records so eager and graph see the same immutable controls.
    return dict(status=digest({job: state[job] for job in PREREQUISITES}), reasoning=reasoning, **reports)


def parse(response, start, *, report_cache=False, record_events=False):
    prompt = finish = usage = None
    events, ids = [], []
    for line in response:
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            break
        chunk = json.loads(payload)
        require(not chunk.get("error"), "Stream error")
        for choice in chunk.get("choices", []):
            require(choice["index"] == 0 and finish is None and usage is None, "Unexpected stream choice")
            if choice.get("prompt_token_ids") is not None:
                require(prompt is None, "Repeated prompt")
                prompt = choice["prompt_token_ids"]
            if part := choice.get("token_ids"):
                events.append((time.perf_counter(), len(part)))
                ids.extend(part)
            finish = choice.get("finish_reason")
        if chunk.get("usage"):
            require(usage is None and finish, "Premature or repeated usage")
            usage = chunk["usage"]
    else:
        raise ValueError("Missing stream terminator")
    require(usage and prompt and events, "Missing usage or prompt")
    extra = {}
    if record_events:
        extra["timeline"] = events
    if report_cache:
        hits = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        require(type(hits) is int and 0 <= hits < len(prompt), "Missing prefix-cache accounting")
        extra["cached_tokens"] = hits
    return dict(**extra, prompt_token_ids=prompt, output_token_ids=ids, start=start, first=events[0][0],
                last=events[-1][0], end=time.perf_counter(), events=len(events), first_event_tokens=events[0][1],
                done=True, finish=finish, prompt_tokens=usage["prompt_tokens"],
                completion_tokens=usage["completion_tokens"])


def request(tokens, cap):
    return dict(model=serve.MODEL, prompt=tokens, max_tokens=cap, temperature=0, seed=7, ignore_eos=False,
                skip_special_tokens=False, add_special_tokens=False, return_token_ids=True)


class Device:
    source = "device"
    fusion_a = False
    recovery = staticmethod(spec_bench.probes)
    snapshot = staticmethod(spec_bench.scrape)
    drain = staticmethod(spec_bench.drain_graph_stats)

    @contextmanager
    def engine(self, cfg, out, index):
        # Give each server a fresh compiler cache outside the evidence tree.
        with (TemporaryDirectory(prefix="dspark-") as cache,
              patch.dict(os.environ, TRITON_CACHE_DIR=cache + "/triton", VLLM_CACHE_ROOT=cache + "/vllm",
                         TORCHINDUCTOR_CACHE_DIR=cache + "/inductor"),
              spec_bench.memory(out), serve.serving(cfg, out, engine=index) as dispatch):
            worker, = dispatch["workers"]
            require(worker["site_sha256"] == cfg["build_sha256"] and "MI210" in worker["device_name"]
                    and worker["rocr"] == "0" and worker["fusion_enabled"] is self.fusion_a
                    and (not self.fusion_a or (cfg["method"] == "dspark" and
                         worker.get("dspark_fusion") == worker["mini_fusion"] == "A")), "Wrong worker")
            yield dispatch

    def batch(self, items):
        barrier = Barrier(len(items), timeout=15)

        def fetch(item):
            body = request(item["input_ids"], item["max_tokens"])
            body.update(stream=True, stream_options={"include_usage": True})
            req = urllib.request.Request(serve.ADDRESS + "/v1/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            barrier.wait()
            start = time.perf_counter()
            with urllib.request.urlopen(req, timeout=300) as response:
                return parse(response, start)

        with ThreadPoolExecutor(max_workers=len(items)) as pool:
            return list(pool.map(fetch, items))


def probe_command(config):
    """Only the isolated eager probe changes this private copy of the validated command."""
    require(config["mode"] == "eager" and config["method"] == "dspark" and config["api_validation"]
            and config["prefix_cache"] is False and config["tp"] == 1, "Unexpected cache probe")
    cmd = serve.serve_command(config)
    cmd[cmd.index("--no-enable-prefix-caching")] = "--enable-prefix-caching"
    return cmd + ["--prefix-cache-retention-interval", "1024"]


def branches():
    # Last full replay page ends at 1088. Only the first 1024 tokens of each branch align.
    history = ([11, 16, 22, 31]*256)
    a = history + [41]*65
    return [a, history + [42]*65, history + [41]*7 + [43]*58, a, a]


def check_branch(raw, tokens, hits, control):
    choice, = raw["choices"]
    ids = choice["token_ids"]
    usage = raw["usage"]
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    require(type(cached) is int and cached == hits and choice["prompt_token_ids"] == tokens
            and usage["prompt_tokens"] == len(tokens) and len(ids) == usage["completion_tokens"] == 32
            and choice["finish_reason"] == "length" and all(type(t) is int and 0 <= t < 200058 for t in ids),
            "Cache accounting or output length")
    require(control is None or ids == control, "Cache probe output mismatch")
    return ids


def cache_probe(root, plan, driver):
    """A standalone process. Public method(), spec_args() and all ordinary launchers stay closed."""
    require(plan["mode"] == "eager" and plan["concurrency"] == 1 and "graph_only" not in plan,
            "Serial eager probe only")
    root.mkdir(parents=True)
    save(root / "plan.json", plan)
    reference = []
    for index, (arm, enabled) in enumerate((("none", False), ("dspark", False), ("dspark", True))):
        cfg = dict(pair.trial(plan, arm), api_validation=True)
        out = root / f"{arm}-{int(enabled)}"
        out.mkdir()
        command = probe_command(cfg) if enabled else serve.serve_command(cfg)
        start = f"probe-{index}"
        if arm == "dspark":
            pair.mark(out, start, "startup")
        # The controller sees a valid cache-off trial. Scope the override to this
        # single-process experiment only. Verify and save the actual live settings.
        with patch.object(serve, "serve_command", return_value=command), driver.engine(cfg, out, index) as dispatch:
            require(read(out / "server-command.json") == command and dispatch["method"] == arm, "Probe launch")
            spec_bench.verify_dispatch(out, arm)
            live = serve.call("/server_info?config_format=json")["vllm_config"]
            cache = live["cache_config"]
            require(cache["enable_prefix_caching"] is enabled and live["model_config"]["max_model_len"] == 4096
                    and live["model_config"]["enforce_eager"] is True and live["parallel_config"]["world_size"] == 1
                    and live["scheduler_config"]["max_num_batched_tokens"] == 512, "Probe deployment")
            if enabled:
                require(cache["prefix_cache_retention_interval"] == 1024 and
                        serve.mini_cache_alignment(cache) == 64, "Unexpected hit geometry")
            save(out / "dispatch.json", dict(dispatch, prefix_cache=enabled, live_cache=cache))
            for i, (tokens, hits) in enumerate(zip(branches(), (0, 1024, 1024, 1088, 0), strict=True)):
                if enabled and i in (0, 4):
                    require(serve.call("/reset_prefix_cache", {})["success"], "Cache reset failed")
                if arm == "dspark":
                    pair.mark(out, start, f"measured-{i}")
                before = driver.snapshot(out, f"{i}-before", arm == "dspark")
                body = dict(request(tokens, 32), ignore_eos=True, stream=False)
                raw = serve.call("/v1/completions", body)
                save(out / f"raw-{i}.json", raw)
                after = driver.snapshot(out, f"{i}-after", arm == "dspark")
                counts = pair.delta(before, after, 1, arm == "dspark")
                ids = check_branch(raw, tokens, hits if enabled else 0, reference[i] if index else None)
                if not index:
                    if i >= 3:
                        require(ids == reference[0], "Unstable ordinary repeat")
                    reference.append(ids)
                append(out / "checks.jsonl", dict(request=i, hits=hits if enabled else 0, ids=digest(ids),
                                                   counters=counts))
        if arm == "dspark":
            verified = [0] * len(branches())
            terminal = [0] * len(branches())
            for seq, call in enumerate(rows(out / "draft-calls.jsonl")):
                require(call["start_id"] == start and call["seq"] == seq and call["query_width"] == 8
                        and call["speculator"] == "MiniDSparkSpeculator", "Wrong cache probe worker")
                kind = pair.kind_of(call, "eager")
                if kind in ("serial", "terminal"):
                    require(call["phase"] in {f"measured-{i}" for i in range(len(verified))},
                            "Unbound proposal")
                    phase = int(call["phase"].split("-")[1])
                    require(not terminal[phase] and call["num_reqs"] == 1, "Unexpected extra verification")
                    if kind == "terminal":
                        terminal[phase] = 1
                    else:
                        verified[phase] += 1
            require(all(n >= max(1, row["counters"]["steps"]-last) for n, last, row in
                        zip(verified, terminal, rows(out / "checks.jsonl"), strict=True)), "Missing proposals")
    save(root / "result.json", dict(diagnostic=True, exact=True, hits=[0, 1024, 1024, 1088, 0]))


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--probe", action="store_true")
    p.add_argument("--graph-only", action="store_true",
                   help="Compare native graph arms without native eager. All fixed gates still apply.")
    p.add_argument("--mode", choices=pair.MODES, default="eager")
    p.add_argument("--concurrency", choices=(1, 2, 4, 16), type=int, default=1)
    p.add_argument("--repeats", type=int, choices=(3, 5), default=3)
    p.add_argument("--controls", type=Path, help="Read-only fixed results directory containing status.json")
    for key in ("inputs", "output"):
        p.add_argument("--"+key, type=Path)
    args = p.parse_args()
    require(not args.graph_only or (args.mode == "decode-graph" and not args.probe),
            "The graph-only study requires decode-graph and excludes the cache probe")
    require(args.mode == "eager" or args.concurrency <= 2, "No DSpark FULL captures for 4 or 16")
    require(not args.probe or (args.mode == "eager" and args.concurrency == 1), "Probe is serial eager")
    selection = {"graph_only": True} if args.graph_only else {}
    if not args.execute:
        print(json.dumps(dict(execute=False, prerequisites=PREREQUISITES, mode=args.mode, probe=args.probe,
                              concurrency=args.concurrency, repeats=args.repeats, order=pair.ORDER,
                              required_fixed_proof=2, native_proof=None if args.probe else 3,
                              workloads=None if args.probe else 12,
                              measured_batches_per_start=None if args.probe else
                              ((12 + args.concurrency - 1) // args.concurrency) * args.repeats,
                              **selection)))
        return
    if not args.controls or not args.output or not args.inputs or sha(args.inputs) != INPUT_SHA:
        p.error("Supply private verified controls, locked inputs and fresh output")
    checkpoint, mtp = Path("/model"), Path("/mtp")
    require(not checkpoint_check(checkpoint, hash_weights=True), "Invalid target")
    build = bench.build_identity()["build_sha256"]
    receipts = admission(args.controls, build, dspark.verify_draft(mtp), require_v2=True)
    plan = dict(source="device", cases=read(args.inputs), mode=args.mode, concurrency=args.concurrency,
                checkpoint=str(checkpoint), mtp=str(mtp), repeats=args.repeats, vllm=check_version(),
                build=build, controls=receipts, inputs_sha256=INPUT_SHA, **selection)
    plan["cases_sha256"] = digest(plan["cases"])
    if args.probe:
        cache_probe(args.output, plan, Device())
    else:
        pair.run(args.output, plan, Device())


if __name__ == "__main__":
    main()
