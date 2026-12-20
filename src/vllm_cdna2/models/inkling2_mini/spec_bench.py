"""Matched Mini TP1 diagnostics. Revalidate eager evidence before graph launches."""

import argparse
import math
import re
import shlex
import statistics
import threading
import time
import urllib.request
import uuid
from contextlib import contextmanager
from pathlib import Path

from vllm_cdna2 import isolation, serve, telemetry
from vllm_cdna2.catalog import MINI, checkpoint_check, model_shape, models
from vllm_cdna2.cli import bench
from vllm_cdna2.io import append, read, rows, save, sha
from vllm_cdna2.models.inkling2 import dspark
from vllm_cdna2.models.inkling2_mini import draft_evidence, dspark_observe
from vllm_cdna2.models.inkling2_mini.dflash import CAP, CAPTURE, TOKENS, VOCAB, verify_draft
from vllm_cdna2.runtime import runtime
from vllm_cdna2.speculation import METHODS

COUNTERS = {
    "steps": "drafts",
    "proposed": "draft_tokens",
    "accepted": "accepted_tokens",
    "verified": "verified_tokens",
}


def metrics(text, speculative):
    names = {
        f"vllm:request_{phase}_time_seconds_{kind}": f"{phase}_{kind}"
        for phase in ("prefill", "decode")
        for kind in ("sum", "count")
    }
    if speculative:
        names.update({f"vllm:spec_decode_num_{name}_total": key for key, name in COUNTERS.items()})
    result = {}
    for line in text.splitlines():
        if speculative and line.startswith("vllm:spec_decode_num_accepted_tokens_per_pos_total{"):
            m = re.fullmatch(r'.*\{[^}]*\bposition="([0-6])"[^}]*\}\s+(\S+)', line)
            if not m or not float(m[2]).is_integer() or float(m[2]) < 0 or "pos" + m[1] in result:
                raise ValueError("Invalid acceptance position or multiple engines")
            result["pos" + m[1]] = int(float(m[2]))
        match = re.fullmatch(r"(vllm:\w+)(?:\{.*\})?\s+(\S+)", line)
        if match and match[1] in names:
            key, value = names[match[1]], float(match[2])
            if (
                key in result
                or not math.isfinite(value)
                or value < 0
                or (not key.endswith("_sum") and not value.is_integer())
            ):
                raise ValueError(f"Invalid or multiple engine series for {key}")
            result[key] = value if key.endswith("_sum") else int(value)
    if missing := set(names.values()) - result.keys():
        raise ValueError(f"Missing engine metrics: {sorted(missing)}")
    return result


def scrape(out, name, speculative):
    with urllib.request.urlopen(serve.ADDRESS + "/metrics", timeout=15) as stream:
        text = stream.read().decode()
    (out / f"{name}.prom").write_text(text, encoding="utf-8")
    return metrics(text, speculative)


def delta(before, after, count, speculative):
    if before.keys() != after.keys():
        raise ValueError("Engine metrics changed during measurement")
    d = {k: after[k] - value for k, value in before.items()}
    if any(d[phase + "_count"] != count or d[phase + "_sum"] <= 0 for phase in ("prefill", "decode")):
        raise ValueError("Request count or phase timing mismatch")
    if speculative:
        if not (
            0 < d["steps"] <= d["proposed"] <= TOKENS * d["steps"]
            and 0 <= d["accepted"] <= d["verified"] <= d["proposed"]
            and d["verified"] > 0
        ):
            raise ValueError("Missing or inconsistent draft counters")
        if {k for k in d if k.startswith("pos")} != {f"pos{i}" for i in range(TOKENS)}:
            raise ValueError("Unexpected acceptance positions")
        positions = [d.get(f"pos{i}", -1) for i in range(TOKENS)]
        if (
            not d["accepted"]
            or d["steps"] < positions[0]
            or min(positions) < 0
            or positions != sorted(positions, reverse=True)
            or sum(positions) != d["accepted"]
        ):
            raise ValueError("Missing, zero or inconsistent acceptance by position")
    return d


def compare(control, candidate):
    if not control or len(control) != len(candidate):
        raise ValueError("Unpaired Mini requests")
    if len({(r["engine"], r["block"]) for r in control}) != len(control):
        raise ValueError("Duplicate paired block")
    ratios, mismatches = [], []
    for a, b in zip(control, candidate, strict=True):
        if not all(bench.complete(row) and bench.valid_stream(row) for row in (a, b)) or any(
            a[k] != b[k] for k in ("engine", "block", "prompt_token_ids")
        ):
            raise ValueError("Invalid or mismatched Mini streams")
        for pos, (left, right) in enumerate(zip(a["output_token_ids"], b["output_token_ids"], strict=True)):
            if left != right:
                mismatches.append(
                    dict(engine=a["engine"], block=a["block"], position=pos, expected=left, observed=right)
                )
                break
        ratios.append(a["tpot_s"] / b["tpot_s"])
    return dict(
        greedy_parity=not mismatches,
        first_divergences=mismatches,
        paired_decode_speedup=statistics.median(ratios) if not mismatches else None,
    )


@contextmanager
def memory(directory):
    stop = threading.Event()

    def collect():
        while not stop.is_set():
            append(directory / "hbm.jsonl", dict(time=time.time(), **telemetry.snapshot()))
            stop.wait(1)

    sampler = threading.Thread(target=collect, daemon=True)
    sampler.start()
    try:
        yield
    finally:
        stop.set()
        sampler.join()


def probes(out):
    # Rebuild the suffix after giving another request the same worker, and
    # check both slot orders on either side of the sliding window.
    a, b = isolation.inputs(*isolation.seeds(serve.prompt_tokens), (65, 1025))["AB"]
    (solo,) = serve.greedy_batch([a])
    (other,) = serve.greedy_batch([b])
    ab = serve.greedy_batch([a, b])
    ba = serve.greedy_batch([b, a])
    (again,) = serve.greedy_batch([a])
    comparisons = [
        isolation.compare_continuations(*args)
        for args in (
            ("A-AB", solo, ab[0]),
            ("B-AB", other, ab[1]),
            ("A-BA", solo, ba[1]),
            ("B-BA", other, ba[0]),
            ("recovery", solo, again),
        )
    ]
    prefix = a + solo["token_ids"][:7]
    (suffix,) = serve.greedy_batch([prefix], max_tokens=9)
    result = dict(checks=comparisons, suffix=suffix)
    save(out / "isolation.json", result)
    if any(x["verdict"] != "pass" for x in comparisons) or suffix["token_ids"] != solo["token_ids"][7:]:
        raise ValueError(f"Isolation or cache recovery failed: {out}")
    return [solo["token_ids"], other["token_ids"], suffix["token_ids"]]


def verify_dispatch(directory, method, *, width_arm=None):
    if method == "none":
        if (directory / "draft.json").exists():
            raise ValueError("Unexpected control draft")
        return
    expected = (
        dspark.expected_dispatch(width_arm)
        if method == "dspark"
        else dict(
            speculator="MiniDFlashSpeculator",
            model="DFlash2Qwen3ForCausalLM",
            capture=list(CAPTURE),
            vocab=VOCAB,
            post_softcap=CAP,
            embedding_norm="Inkling2RMSNorm",
            steps=TOKENS,
        )
    )
    if read(directory / "draft.json") != expected:
        raise ValueError(f"Unexpected {method} dispatch")


def drain_graph_stats():
    # The server prints aggregated graph statistics every 10s. Drain
    # outside request timings before reading the relevant log window.
    time.sleep(12)


def measure(trial, directory, index, blocks, smoke, *, profile_decode=False):
    method = trial["method"]
    speculative = method != "none"
    graph = trial["mode"] == "decode-graph"
    version = trial.get("draft_evidence_version", 1)
    if type(profile_decode) is not bool or (
        profile_decode
        and (
            not graph
            or method not in ("none", "dspark")
            or smoke is not False
            or type(index) is not int
            or index != 0
            or type(blocks) is not int
            or blocks != 5
            or type(version) is not int
            or version != 2
        )
    ):
        raise ValueError("Decode capture requires the first five-block proof-v2 graph engine")
    directory.mkdir()
    drain = method == "dspark" and version == 2
    start_id = uuid.uuid4().hex
    if method == "dspark":
        draft_evidence.mark(directory, start_id, "startup")
        if drain:
            dspark_observe.arm_v2(directory, start_id, smoke)
        elif smoke:
            dspark_observe.arm(directory, start_id)
    save(directory / "trial.json", trial)
    log = directory / "logs/server.log"
    options = {"profile": True} if profile_decode else {}
    with memory(directory), serve.serving(trial, directory, engine=index, **options) as dispatch:
        if (
            dispatch["method"] != method
            or dispatch["prefix_cache"]
            or dispatch["mode_requested"] != trial["mode"]
            or len(dispatch["workers"]) != 1
            or dispatch["workers"][0].get("method") != method
        ):
            raise ValueError("Missing worker identity or method mismatch")
        verify_dispatch(directory, method)
        dispatch.update(start_id=start_id, build_sha256=trial["build_sha256"])
        save(directory / "dispatch.json", dispatch)
        if method == "dspark":
            draft_evidence.mark(directory, start_id, "recovery")
        recovery = probes(directory)
        if drain:
            dspark_observe.wait_for_returns(directory, "recovery")
        tokens = bench.prompt(bench.PROMPTS[index])
        for block in range(0 if smoke else -3, blocks):
            if block == 0:
                if graph:
                    drain_graph_stats()
                offset = log.stat().st_size
                before = scrape(directory, "before", speculative)
            if method == "dspark":
                phase = f"warmup-{-block}" if block < 0 else f"measured-{block}"
                draft_evidence.mark(directory, start_id, phase)
            capture = profile_decode and block == 4
            if capture:
                # Dedicated profile engines only. Keep the original five-block
                # graph and counter windows intact for the normal proof checks.
                drain_graph_stats()
                trace_offset = log.stat().st_size
                scrape(directory, "trace-before", speculative)
                save(
                    directory / "capture.json", dict(block=block, log_offset=trace_offset, delay_iterations=3)
                )
                serve.call("/start_profile", {"profile_prefix": "decode", "delay_iterations": 3})
            try:
                row = serve.stream_request(tokens, 128, f"{index}-{block}")
                row.update(engine=index, block=block, concurrency=1)
                append(directory / ("warmups.jsonl" if block < 0 else "requests.jsonl"), row)
                if not bench.complete(row) or not bench.valid_stream(row):
                    raise ValueError(f"Incomplete stream at {directory} block {block}")
                if drain:
                    dspark_observe.wait_for_returns(directory, phase)
            finally:
                if capture:
                    serve.call("/stop_profile", {}, timeout=300)
        after = scrape(directory, "after", speculative)
        changes = delta(before, after, blocks, speculative)
        save(directory / "counters.json", changes)
        if graph:
            drain_graph_stats()
        if speculative and method != "dspark":
            execution = read(directory / "draft-execution.json")
            if execution != dict(
                speculator=read(directory / "draft.json")["speculator"],
                modes=[trial["mode"]],
                width=TOKENS + 1,
            ):
                raise ValueError("Missing draft execution or unexpected eager fallback")
    if graph:
        counts = serve.graph_counts(log.read_bytes()[offset:].decode(errors="replace"))
        width = TOKENS + 1 if speculative else 1
        minimum = max(blocks, changes["steps"]) if speculative else blocks * 127
        save(
            directory / "graphs.json",
            dict(full_counts=counts, target_width=width, log_offset=offset, minimum=minimum),
        )
        if counts.get(str(width), 0) < minimum:
            raise ValueError("Missing FULL target replay evidence")
    if method == "dspark":
        verification = draft_evidence.verify_versioned(
            directory,
            start_id,
            trial["mode"],
            blocks,
            0 if smoke else 3,
            changes["steps"],
            TOKENS + 1,
            version=version,
        )
        save(directory / "draft-verification.json", verification)
    if graph:
        dispatch.update(full_graph_counts=counts, graph_replay_verified=True)
        save(directory / "dispatch.json", dispatch)
    hbm = telemetry.summarize(rows(directory / "hbm.jsonl"))
    if len(hbm) != 1 or hbm[0]["samples"] < 1 or hbm[0]["sampled_peak_bytes"] <= 0:
        raise ValueError("Expected sampled peak HBM from one visible MI210")
    return dict(
        counters=changes,
        recovery=recovery,
        peak_hbm_bytes=hbm[0]["sampled_peak_bytes"],
        start_id=dispatch["start_id"],
    )


def evidence(directory):
    return {
        p.relative_to(directory).as_posix(): sha(p)
        for p in directory.glob("*-*/*")
        if p.is_file() and p.suffix in (".json", ".jsonl", ".prom")
    }


def checked_recovery(path):
    record = read(path / "isolation.json")
    checks = record["checks"]
    if len(checks) != 5:
        raise ValueError("Incomplete isolation evidence")
    a, b = (item["expected"] for item in checks[:2])
    suffix = record["suffix"]
    if (
        len(a["prompt_token_ids"]) != 65
        or len(b["prompt_token_ids"]) != 1025
        or suffix["prompt_token_ids"] != a["prompt_token_ids"] + a["token_ids"][:7]
        or suffix["token_ids"] != a["token_ids"][7:]
    ):
        raise ValueError("Suffix or prompt mismatch")
    if len(suffix["logprobs"]) != 9 or not all(math.isfinite(v) for v in suffix["logprobs"]):
        raise ValueError("Incomplete recovery suffix")
    for check, label, target in zip(
        checks, ("A-AB", "B-AB", "A-BA", "B-BA", "recovery"), (a, b, a, b, a), strict=True
    ):
        if (
            len(target["token_ids"]) != 16
            or check["verdict"] != "pass"
            or not all(math.isfinite(v) for v in target["logprobs"] + check["observed"]["logprobs"])
            or check != isolation.compare_continuations(label, target, check["observed"])
        ):
            raise ValueError("Recovery failed")
    return [(row["prompt_token_ids"], row["token_ids"]) for row in (a, b, suffix)]


def require_eager(directory, plan):
    report = read(directory / "result.json")
    verify_complete(directory, report, plan, "eager")


def verify_complete(directory, report, plan, mode, eager=None):
    """Rebuild receipts from files before admitting graph runs or reporting a ratio."""
    if (
        report.get("mode") != mode
        or plan["smoke"]
        or plan["warmups"] != 3
        or report.get("gates_passed") is not True
        or report.get("greedy_parity") is not True
        or report.get("first_divergences") != []
        or report.get("plan") != plan
        or not report.get("evidence")
        or report["evidence"] != evidence(directory)
    ):
        raise ValueError(f"Missing, changed or incompatible {mode} evidence")
    paired = plan["methods"] == ["none", "dspark"]
    if paired:
        if (
            plan["prompts"] != list(bench.PROMPTS)
            or plan["input_tokens"] != 1024
            or plan["output_tokens"] != 128
            or set(plan["locks"]) != {"dspark"}
            or {p.name for p in directory.iterdir() if p.is_dir()}
            != {f"{m}-{i}" for m in plan["methods"] for i in range(2)}
        ):
            raise ValueError("Unexpected DSpark workload")
        if mode == "decode-graph":
            if eager is None or report.get("eager_sha256") != sha(eager / "result.json"):
                raise ValueError("Eager report changed")
            require_eager(eager, plan)
    starts = set()
    prompts = set()
    streams = {}
    for method in plan["methods"]:
        streams[method] = []
        for index in range(2):
            path = directory / f"{method}-{index}"
            verify_dispatch(path, method)
            if not all(
                (path / name).is_file()
                for name in (
                    "trial.json",
                    "server-command.json",
                    "isolation.json",
                    "dispatch.json",
                    "counters.json",
                    "requests.jsonl",
                    "warmups.jsonl",
                    "hbm.jsonl",
                    "before.prom",
                    "after.prom",
                )
            ):
                raise ValueError(f"Incomplete {mode} evidence")
            dispatch = read(path / "dispatch.json")
            trial = read(path / "trial.json")
            if paired:
                worker = read(path / "worker-0.json")
                if (
                    dispatch["workers"] != [worker]
                    or worker.get("rank") != 0
                    or worker.get("rocr") != "0"
                    or len(list(path.glob("worker-*.json"))) != 1
                ):
                    raise ValueError("Missing or changed TP1 worker")
            if (
                trial["method"] != method
                or trial["mode"] != mode
                or trial["prefix_cache"]
                or trial.get("draft_evidence_version", 1) != plan.get("draft_evidence_version", 1)
                or trial["build_sha256"] != plan["build"]
                or trial["revision"] != plan["revision"]
                or trial["image"] != plan["image"]
                or trial["tp"] != 1
                or trial["model"] != MINI
                or trial["runtime"] != "plugin"
                or dispatch["engine"] != index
                or read(path / "server-command.json") != serve.serve_command(trial)
                or dispatch["build_sha256"] != plan["build"]
                or len(dispatch["workers"]) != 1
                or dispatch["workers"][0]["method"] != method
                or dispatch["method"] != method
                or dispatch["mode_requested"] != mode
                or dispatch["prefix_cache"]
                or dispatch["start_id"] in starts
                or not dispatch["start_id"]
            ):
                raise ValueError(f"{mode} start identity mismatch")
            starts.add(dispatch["start_id"])
            spec = method != "none"
            snapshots = [
                metrics((path / f"{name}.prom").read_text(encoding="utf-8"), spec)
                for name in ("before", "after")
            ]
            counters = delta(*snapshots, plan["blocks"], spec)
            if counters != read(path / "counters.json"):
                raise ValueError("Missing measured acceptance")
            start = report[method]["starts"][index]
            hbm = telemetry.summarize(rows(path / "hbm.jsonl"))
            if (
                len(hbm) != 1
                or hbm[0]["samples"] <= 0
                or hbm[0]["sampled_peak_bytes"] <= 0
                or start["peak_hbm_bytes"] != hbm[0]["sampled_peak_bytes"]
                or start["start_id"] != dispatch["start_id"]
                or start["counters"] != counters
            ):
                raise ValueError("Inconsistent engine, timing or memory evidence")
            if mode == "decode-graph":
                if eager is None:
                    raise ValueError("Graph verification requires the matched eager run")
                receipt = read(path / "graphs.json")
                log = (path / "logs/server.log").read_bytes()
                offset = receipt["log_offset"]
                counts = serve.graph_counts(log[offset:].decode(errors="replace"))
                width = TOKENS + 1 if spec else 1
                minimum = max(plan["blocks"], counters["steps"]) if spec else plan["blocks"] * 127
                if (
                    not 0 <= offset < len(log)
                    or counts.get(str(width), 0) < minimum
                    or receipt
                    != dict(log_offset=offset, full_counts=counts, target_width=width, minimum=minimum)
                    or not dispatch["graph_replay_verified"]
                    or dispatch["full_graph_counts"] != counts
                ):
                    raise ValueError("Invalid FULL target log or graph receipt")
            if method == "dspark":
                verification = draft_evidence.verify_versioned(
                    path,
                    dispatch["start_id"],
                    mode,
                    plan["blocks"],
                    3,
                    counters["steps"],
                    TOKENS + 1,
                    version=plan.get("draft_evidence_version", 1),
                )
                if read(path / "draft-verification.json") != verification:
                    raise ValueError("DSpark verification changed")
            elif spec and read(path / "draft-execution.json")["modes"] != [mode]:
                raise ValueError(f"No verified {mode} draft")
            recovery = checked_recovery(path)
            if start["recovery"] != [tokens for prompt, tokens in recovery] or recovery != checked_recovery(
                directory / f"none-{index}"
            ):
                raise ValueError(f"{mode} recovery failed")
            if eager and checked_recovery(path) != checked_recovery(eager / path.name):
                raise ValueError("Graph recovery differs from eager")
            warmups = rows(path / "warmups.jsonl")
            if len(warmups) != 3:
                raise ValueError("Incomplete warmup evidence")
            prompt_ids = warmups[0]["prompt_token_ids"]
            prompts.add(tuple(prompt_ids))
            for name, count in (("warmups", 3), ("requests", plan["blocks"])):
                data = rows(path / f"{name}.jsonl")
                if name == "requests":
                    streams[method].extend(data)
                control = rows(directory / f"none-{index}" / f"{name}.jsonl")
                start = -3 if name == "warmups" else 0
                if (
                    [(r["engine"], r["block"]) for r in data] != [(index, start + i) for i in range(count)]
                    or len(prompt_ids) != 1024
                    or any(r["prompt_token_ids"] != prompt_ids for r in data)
                    or not compare(control, data)["greedy_parity"]
                ):
                    raise ValueError(f"{mode} greedy replay failed")
                if eager and not compare(rows(eager / path.name / f"{name}.jsonl"), data)["greedy_parity"]:
                    raise ValueError("Graph stream differs from eager")
        if paired:
            cohort = report[method]["starts"]
            totals = {k: sum(s["counters"][k] for s in cohort) for k in cohort[0]["counters"]}
            if len(cohort) != 2 or report[method]["counters"] != totals:
                raise ValueError("Changed DSpark aggregate counters")
    if paired:
        candidate = report["dspark"]
        c = candidate["counters"]
        ratio = compare(streams["none"], streams["dspark"])["paired_decode_speedup"]
        if (
            len(prompts) != 2
            or candidate["acceptance_by_position"] != [c[f"pos{i}"] / c["steps"] for i in range(7)]
            or candidate["acceptance"] != c["accepted"] / c["proposed"]
            or report["paired_decode_speedup"] != ratio
            or candidate["paired_decode_speedup"] != ratio
        ):
            raise ValueError("Invalid prompt pair, acceptance or paired ratio")


def run(
    directory,
    checkpoint,
    draft,
    blocks,
    mode="eager",
    *,
    method="dflash2",
    mtp=None,
    smoke=False,
    eager=None,
    proof_v2=False,
):
    if (
        method not in (*METHODS, "all")
        or (proof_v2 and (method != "dspark" or (not smoke and blocks != 5)))
        or blocks < 1
        or (smoke and mode != "eager")
        or mode not in ("eager", "decode-graph")
        or (eager and mode != "decode-graph")
    ):
        raise ValueError("Invalid comparison or smoke mode")
    arms = list(METHODS) if method == "all" else ["none"] + ([method] if method != "none" else [])
    if ("dspark" in arms) != (mtp is not None) or ("dflash2" in arms) != (draft is not None):
        raise ValueError("Draft paths must match the selected methods")
    if errors := checkpoint_check(checkpoint, hash_weights=True):
        raise ValueError(f"Mini verification failed: {errors}")
    locks = {}
    if mtp:
        locks["dspark"] = dspark.verify_draft(mtp)
    if draft:
        locks["dflash2"] = verify_draft(draft)
    target = models()[MINI]
    trial = dict(
        checkpoint=str(checkpoint),
        runtime="plugin",
        tp=1,
        mode=mode,
        prefix_cache=False,
        model=MINI,
        revision=target["revision"],
        shape=model_shape(target),
        image=runtime()["stock_image"],
        **bench.build_identity(),
    )
    blocks = 1 if smoke else blocks
    plan = dict(
        methods=arms,
        locks=locks,
        blocks=blocks,
        smoke=smoke,
        warmups=0 if smoke else 3,
        input_tokens=1024,
        output_tokens=128,
        build=trial["build_sha256"],
        image=trial["image"],
        revision=trial["revision"],
        prompts=list(bench.PROMPTS),
    )
    if proof_v2:
        trial["draft_evidence_version"] = plan["draft_evidence_version"] = 2
    if mode == "decode-graph":
        eager = eager or directory.parent / "eager"
        require_eager(eager, plan)
        eager_sha256 = sha(eager / "result.json")
    directory.mkdir(parents=True, exist_ok=False)
    command = [
        "python",
        "-m",
        "vllm_cdna2.models.inkling2_mini.spec_bench",
        "--method",
        method,
        "--mode",
        mode,
        "--blocks",
        str(blocks),
        "--checkpoint",
        str(checkpoint),
        "--output",
        f"{directory}-replay",
    ]
    for arg, path in (("--mtp", mtp), ("--draft", draft), ("--eager-results", eager)):
        if path:
            command += [arg, str(path)]
    if smoke:
        command.append("--smoke")
    if proof_v2:
        command.append("--proof-v2")
    report = dict(
        plan=plan,
        mode=mode,
        diagnostic=True,
        gates_passed=False,
        paired_decode_speedup=None,
        replay=shlex.join(command),
    )
    if eager:
        report["eager_sha256"] = eager_sha256
    save(directory / "result.json", report)
    data = {arm: [] for arm in arms}
    starts = {arm: [] for arm in arms}
    paths = {"none": {}, "dspark": {"mtp": str(mtp)}, "dflash2": {"draft": str(draft)}}
    for index in range(1 if smoke else 2):
        for arm in arms if not index else reversed(arms):
            out = directory / f"{arm}-{index}"
            print(f"Starting {arm} for prompt {index}", flush=True)
            config = dict(trial, method=arm, **paths[arm])
            starts[arm].append(measure(config, out, index, blocks, smoke))
            data[arm].extend(rows(out / "warmups.jsonl") + rows(out / "requests.jsonl"))
    failures, ratios = [], {}
    for arm in arms:
        cohort = starts[arm]
        measured = [row for row in data[arm] if row["block"] >= 0]
        stats = {k: sum(s["counters"][k] for s in cohort) for k in cohort[0]["counters"]}
        details = report[arm] = dict(
            counters=stats,
            starts=cohort,
            peak_hbm_bytes=max(s["peak_hbm_bytes"] for s in cohort),
            median_decode_tps=statistics.median(1 / r["tpot_s"] for r in measured),
            median_ttft_s=statistics.median(r["ttft_s"] for r in measured),
            median_total_s=statistics.median(r["end"] - r["start"] for r in measured),
            mean_prefill_s=stats["prefill_sum"] / len(measured),
            mean_decode_s=stats["decode_sum"] / len(measured),
        )
        if arm != "none":
            details.update(
                acceptance=stats["accepted"] / stats["proposed"],
                accepted_per_step=stats["accepted"] / stats["steps"],
                acceptance_by_position=[stats[f"pos{i}"] / stats["steps"] for i in range(TOKENS)],
            )
            pairs = compare(data["none"], data[arm])
            failures.extend(dict(method=arm, **x) for x in pairs["first_divergences"])
            for i, (control, candidate) in enumerate(zip(starts["none"], cohort, strict=True)):
                if control["recovery"] != candidate["recovery"]:
                    failures.append(
                        dict(
                            method=arm,
                            engine=i,
                            stage="recovery",
                            expected=control["recovery"],
                            observed=candidate["recovery"],
                        )
                    )
            ratios[arm] = compare([r for r in data["none"] if r["block"] >= 0], measured)[
                "paired_decode_speedup"
            ]
    report.update(
        greedy_parity=not failures,
        first_divergences=failures,
        gates_passed=not failures,
        evidence=evidence(directory),
    )
    if not failures and not smoke:
        for arm, ratio in ratios.items():
            report[arm]["paired_decode_speedup"] = ratio
    if len(arms) == 2:
        candidate = report[arms[1]]
        report.update(
            acceptance=candidate["acceptance"],
            accepted_per_step=candidate["accepted_per_step"],
            paired_decode_speedup=candidate.get("paired_decode_speedup"),
        )
    if method == "dspark" and not failures and not smoke:
        # The on-disk report remains failed with no ratio until all checks succeed.
        verify_complete(directory, report, plan, mode, eager)
    save(directory / "result.json", report)
    if failures:
        save(directory / "first-failure.json", dict(failures[0], replay=report["replay"]))
        raise ValueError("Greedy output diverged. See first-failure.json and the paired raw requests")
    print(f"Matched {arms} in {mode}. Diagnostic results in {directory}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path("/model"))
    parser.add_argument("--draft", type=Path)
    parser.add_argument("--mtp", type=Path)
    parser.add_argument(
        "--method",
        choices=(*METHODS, "all"),
        default="dflash2",
        help="Pair with none. Omission retains the existing DFlash2 benchmark.",
    )
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--mode", choices=("eager", "decode-graph"), default="eager")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--proof-v2", action="store_true", help="Require scheduler and worker DSpark evidence"
    )
    parser.add_argument("--eager-results", type=Path)
    args = parser.parse_args()
    if args.method in ("dflash2", "all"):
        args.draft = (args.draft or Path("/draft")).resolve()
    if args.method in ("dspark", "all"):
        args.mtp = (args.mtp or Path("/mtp")).resolve()
    run(
        args.output,
        args.checkpoint.resolve(),
        args.draft,
        args.blocks,
        args.mode,
        method=args.method,
        mtp=args.mtp,
        smoke=args.smoke,
        proof_v2=args.proof_v2,
        eager=args.eager_results,
    )


if __name__ == "__main__":
    main()
