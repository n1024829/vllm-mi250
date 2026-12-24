"""Counterbalanced Mini TP1 prefill diagnostics. Keep all raw evidence private."""

import argparse
import json
import math
import os
from pathlib import Path
from statistics import median

from vllm_cdna2 import catalog, isolation, profile, runtime, serve
from vllm_cdna2.io import read, save
from vllm_cdna2.models.inkling2_mini import parity_check
from vllm_cdna2.models.mistral5_nano import mini_4k

LENGTHS = (511, 512, 513, 767, 768, 769)
BUDGETS = (512, 1024)
METRICS = ("queue", "prefill", "ttft", "tpot", "elapsed")


def cases(direction):
    for size in LENGTHS if direction == "up" else reversed(LENGTHS):
        for index in range(3):
            yield f"{size}-{index}", [151 + index] * size


def spread(values):
    return dict(median=median(values), min=min(values), max=max(values))


def check_stream(row, tag, prompt, length):
    ids = row.get("output_token_ids")
    if (
        row.get("prompt_id") != tag
        or row.get("input_tokens") != len(prompt)
        or row.get("prompt_token_ids") != prompt
        or row.get("status") != "pass"
        or row.get("finish_reason") != "length"
        or row.get("done") is not True
        or type(row.get("first_event_tokens")) is not int
        or row.get("first_event_tokens") != 1
        or type(row.get("output_tokens")) is not int
        or row.get("output_tokens") != length
        or not isinstance(ids, list)
        or len(ids) != length
        or any(type(i) is not int or i < 0 for i in ids)
    ):
        raise ValueError("Mini prompt, launch order or output mismatch")
    return ids


def check_clock(row):
    keys = ("start", "first", "last", "end")
    values = [row.get(key) for key in keys]
    if any(type(value) not in (float, int) or not math.isfinite(value) for value in values):
        raise ValueError("Invalid client timestamp")
    start, first, last, end = values
    if not start < first < last <= end:
        raise ValueError("Inconsistent client clock")
    for key, measured in (
        ("ttft_s", first - start),
        ("tpot_s", (last - first) / 7),
        ("elapsed_s", end - start),
    ):
        value = row.get(key)
        if type(value) not in (float, int) or not math.isclose(value, measured, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError("Inconsistent client clock")


def same_trace_summary(saved, rebuilt):
    """Compare trace summaries exactly except for float summation-order noise."""
    if isinstance(saved, dict):
        return (
            isinstance(rebuilt, dict)
            and saved.keys() == rebuilt.keys()
            and all(same_trace_summary(saved[key], rebuilt[key]) for key in saved)
        )
    if isinstance(saved, list):
        return (
            isinstance(rebuilt, list)
            and len(saved) == len(rebuilt)
            and all(same_trace_summary(a, b) for a, b in zip(saved, rebuilt, strict=True))
        )
    if isinstance(saved, bool) or isinstance(rebuilt, bool):
        return type(saved) is type(rebuilt) and saved == rebuilt
    if isinstance(saved, int) and isinstance(rebuilt, int):
        return saved == rebuilt
    if isinstance(saved, float) and isinstance(rebuilt, float):
        return (
            math.isfinite(saved)
            and math.isfinite(rebuilt)
            and math.isclose(saved, rebuilt, rel_tol=0.0, abs_tol=1e-9)
        )
    return type(saved) is type(rebuilt) and saved == rebuilt


def allocation_error(environment, devices, *, version_ok, default_target):
    """Return why an allocated qualification launch is not one MI210 die."""
    job = environment.get("SLURM_JOB_ID")
    if not job or environment.get("SLURM_JOB_PARTITION") != "MI210":
        return "Use an allocated MI210 Slurm compute node"
    if not default_target:
        return "Use the default Mini target without fusion"
    if len(devices) != 1:
        return "Expected one MI210 gfx90a device and pinned vLLM"
    device = devices[0]
    if (
        not device.get("supported")
        or device.get("arch") != "gfx90a"
        or "MI210" not in str(device.get("name", ""))
        or not version_ok
    ):
        return "Expected one MI210 gfx90a device and pinned vLLM"
    return None


def paired(streams, order, references=None):
    """Reduce one complete launch pair. Always subtract 512 from 1024."""
    if order not in (BUDGETS, BUDGETS[::-1]):
        raise ValueError("Expected one start per budget")
    expected = (
        (budget, direction, key, prompt)
        for budget in order
        for direction in ("up", "down")
        for key, prompt in cases(direction)
    )
    outputs = {} if references is None else references.copy()
    groups = {}
    for row, (budget, direction, key, prompt) in zip(streams, expected, strict=True):
        ids = check_stream(row, f"{budget}-{direction}-{key}", prompt, 8)
        if row["budget"] != budget or row["direction"] != direction or ids != outputs.setdefault(key, ids):
            raise ValueError("Mini prompt, launch order or output mismatch")
        group = groups.setdefault((budget, len(prompt)), [])
        sample = {}
        for metric in METRICS:
            raw = row[metric + "_s"]
            if type(raw) not in (float, int):
                raise ValueError("Invalid Mini timing")
            value = raw * 1000
            if not math.isfinite(value) or value < 0 or (not value and metric != "queue"):
                raise ValueError("Invalid Mini timing")
            sample[metric] = value
        check_clock(row)
        group.append(sample)

    by_length = {}
    for size in LENGTHS:
        metrics = {}
        for metric in METRICS:
            a, b = ([s[metric] for s in groups[budget, size]] for budget in BUDGETS)
            metrics[metric] = {
                "512": spread(a),
                "1024": spread(b),
                "delta": spread([y - x for x, y in zip(a, b, strict=True)]),
            }
        by_length[str(size)] = metrics
    return dict(launch_order=list(order), pairs_per_length=6, milliseconds=by_length)


def check_worker(directory, references, *, batches):
    result = serve.decode_consistency(directory, list(range(2, 130)))
    if parity_check.scores(result):
        raise ValueError("Mini teacher drift")
    evidence = {}
    for size in LENGTHS:
        prompts = [[151 + i] * size for i in range(3)]
        singles = [serve.greedy_batch([prompt], max_tokens=8)[0] for prompt in prompts]
        orders = [singles]
        if batches:
            orders.extend(
                [
                    serve.greedy_batch(prompts, max_tokens=8),
                    serve.greedy_batch(prompts[::-1], max_tokens=8)[::-1],
                ]
            )
        evidence[str(size)] = orders
        for responses in orders:
            for index, (prompt, actual) in enumerate(zip(prompts, responses, strict=True)):
                if actual["prompt_token_ids"] != prompt or len(actual["token_ids"]) != 8:
                    raise ValueError("Incomplete Mini reference")
                key = f"{size}-{index}"
                ref = references.setdefault(key, actual)
                check = isolation.compare_continuations(key, ref, actual)
                if check["verdict"] != "pass":
                    save(directory / "drift.json", check)
                    raise ValueError("Mini continuation drift")
    save(directory / "continuations.json", evidence)


def trace_evidence(directory, phase, size, budget):
    paths = list((directory / "traces").glob(f"{phase}{size}_*.pt.trace.json*"))
    if len(paths) != 1:
        raise ValueError("Expected one worker trace")
    prefill = phase == "prefill"
    summary = profile.trace_summary(paths[0], phase, size if prefill else 7)
    chunks = [min(budget, size - start) for start in range(0, size, budget)] if prefill else [1] * 7
    if (
        [s["tokens"] for s in summary["scheduled_steps"]] != chunks
        or summary["graph_launches"]
        or "kernel_span_ms" not in summary
    ):
        raise ValueError("Missing or unexpected eager scheduler work")
    return summary


def capture(directory, budget, references):
    results = {}
    for phase, size in [("prefill", n) for n in LENGTHS] + [("decode", 512), ("decode", 768)]:
        ref = references[f"{size}-0"]
        prefix = f"{phase}{size}"
        # GPUWorker calls profiler.step before each iteration. Check the resulting annotations below.
        prefill = phase == "prefill"
        delay = 0 if prefill else math.ceil(size / budget) + 1
        length = 1 if prefill else 8
        serve.call("/start_profile", {"profile_prefix": prefix, "delay_iterations": delay})
        try:
            row = serve.stream_request(ref["prompt_token_ids"], length, prefix)
            save(directory / f"{prefix}.json", row)
            if check_stream(row, prefix, ref["prompt_token_ids"], length) != ref["token_ids"][:length]:
                raise ValueError("Profiled stream drift")
        finally:
            serve.call("/stop_profile", {}, timeout=300)
        results[prefix] = trace_evidence(directory, phase, size, budget)
        save(directory / "kernels.json", results)


def experiment(model, out, identity):
    references = {}
    build = runtime.site_hash()

    def launch(stage, budget, streams=None):
        directory = out / f"{stage}-{budget}"
        trial = dict(mini_4k.trial(model), chunk_budget=budget)
        tracing = stage == "trace"
        if tracing:
            (directory / "traces").mkdir(parents=True)
        with serve.serving(trial, directory, profile=tracing) as dispatch:
            (worker,) = dispatch["workers"]
            if (
                worker["rank"] != 0
                or worker["method"] != "none"
                or worker["site_sha256"] != build
                or worker["mini_fusion"] is not None
                or worker["fusion_enabled"] is not False
            ):
                raise ValueError("Unexpected Mini worker build or dispatch")
            check_worker(directory, references, batches=stage == "check")
            if tracing:
                capture(directory, budget, references)
            elif streams is not None:
                for direction in ("up", "down"):
                    for key, prompt in cases(direction):
                        row = mini_4k.stream(prompt, references[key], f"{budget}-{direction}-{key}")
                        streams.append(dict(budget=budget, direction=direction, **row))
                    save(out / f"{stage}.json", streams)
        if catalog.checkpoint_identity(model) != identity:
            raise ValueError("Changed Mini snapshot")

    for budget in BUDGETS:
        launch("check", budget)
    save(out / "references.json", references)
    timings = []
    for stage, order in (("forward", BUDGETS), ("reverse", BUDGETS[::-1])):
        streams = []
        for budget in order:
            launch(stage, budget, streams)
        timings.append(paired(streams, order, {k: v["token_ids"] for k, v in references.items()}))
        save(out / f"{stage}-summary.json", timings[-1])
    for budget in BUDGETS:
        launch("trace", budget)
    save(out / "complete.json", dict(timings=timings, trace_budgets=BUDGETS))


def review(out):
    """Audit a completed study offline. Never infer job success from timing evidence."""
    complete = read(out / "complete.json")
    refs = read(out / "references.json")
    items = list(cases("up"))
    if not isinstance(refs, dict) or set(refs) != {key for key, _ in items}:
        raise ValueError("Incomplete or mismatched references")
    expected = {}
    for key, prompt in items:
        ref = refs[key]
        if not isinstance(ref, dict) or ref.get("prompt_token_ids") != prompt:
            raise ValueError("Changed reference prompt")
        expected[key] = ref.get("token_ids")
    results = []
    warnings = []
    changes = {}
    for stage, order in (("forward", BUDGETS), ("reverse", BUDGETS[::-1])):
        rows = read(out / f"{stage}.json")
        result = paired(rows, order, expected)
        if result != read(out / f"{stage}-summary.json"):
            raise ValueError("Stale timing report")
        results.append(result)
        for size, stats in result["milliseconds"].items():
            for metric in METRICS:
                delta = stats[metric]["delta"]["median"]
                key = f"{size}/{metric}"
                if key in changes and changes[key] * delta < 0:
                    warnings.append(f"order reversal {key}")
                changes[key] = delta
                if metric != "ttft" and delta > 0:
                    warnings.append(f"{stage} regression {key}")
                if metric == "ttft" and size == "768" and delta >= 0:
                    warnings.append(f"{stage} no improvement {key}")
    if complete != dict(timings=results, trace_budgets=list(BUDGETS)):
        raise ValueError("Incomplete or mismatched study")
    spans = {}
    for budget in BUDGETS:
        directory = out / f"trace-{budget}"
        rebuilt = {}
        for phase, sizes in (("prefill", LENGTHS), ("decode", (512, 768))):
            for size in sizes:
                key = f"{phase}{size}"
                sample = read(directory / f"{key}.json")
                ref = refs[f"{size}-0"]
                length = 1 if phase == "prefill" else 8
                if check_stream(sample, key, ref["prompt_token_ids"], length) != ref["token_ids"][:length]:
                    raise ValueError("Trace stream mismatch")
                rebuilt[key] = trace_evidence(directory, phase, size, budget)
        if not same_trace_summary(read(directory / "kernels.json"), rebuilt):
            raise ValueError("Stale trace summary")
        spans[budget] = {k: v["kernel_span_ms"] for k, v in rebuilt.items()}
    return dict(
        action="retain default" if warnings else "review follow-up",
        warnings=warnings,
        orders=results,
        kernel_span_ms=spans,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    audit = sub.add_parser("review")
    audit.add_argument("directory", type=Path)
    replay = sub.add_parser("report")
    replay.add_argument("streams", type=Path)
    replay.add_argument("--reverse", action="store_true")
    run = sub.add_parser("run")
    run.add_argument("--checkpoint", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "review":
        print(json.dumps(review(args.directory), indent=2, allow_nan=False))
        return
    if args.mode == "report":
        print(json.dumps(paired(read(args.streams), BUDGETS[::-1] if args.reverse else BUDGETS), indent=2))
        return

    if not os.getenv("SLURM_JOB_ID") or os.getenv("SLURM_JOB_PARTITION") != "MI210":
        parser.error("Use an allocated MI210 Slurm compute node")
    if runtime.profile() != (True, None) or os.getenv("VLLM_CDNA2_DSPARK_FUSION"):
        parser.error("Use the default Mini target without fusion")
    import torch

    from vllm_cdna2.plugin import capability

    devices = capability(torch)
    error = allocation_error(
        os.environ,
        devices,
        version_ok=runtime.check_version() == runtime.rocm_build(),
        default_target=True,
    )
    if error:
        parser.error(error)
    args.output.mkdir(parents=True)
    model = args.checkpoint.resolve()
    identity = mini_4k.check(model)
    save(
        args.output / "inventory.json",
        dict(
            device=devices[0],
            build=runtime.build_identity(),
            checkpoint=identity,
            revision=catalog.models()[catalog.MINI]["revision"],
            job=os.environ["SLURM_JOB_ID"],
        ),
    )
    experiment(model, args.output, identity)


if __name__ == "__main__":
    main()
