"""Profile warm, serial Mini requests in a dedicated vLLM server on gfx90a."""

import argparse
import gzip
import json
import math
import re
import statistics
import time
from collections import defaultdict
from pathlib import Path

from vllm_cdna2 import serve
from vllm_cdna2.catalog import MINI, checkpoint_check, model_shape, models
from vllm_cdna2.io import append, read, rows, save
from vllm_cdna2.trace import category

# vLLM 0.35.0 GPUWorker.annotate_profile, detailed_trace_annotation=False.
STEP = re.compile(r"execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)")
KERNEL_FILES = {
    "_quantize_rows": "vllm_cdna2",
    "_grouped_mm": "vllm_cdna2",
    "_mini_one": "vllm_cdna2",
    "_rel_attention_kernel": "attention",
    "_split_combine_kernel": "attention",
    "_gate_sink_kernel": "attention",
    "_log_scaling_tau_kernel": "attention",
    "_attn_res_row_kernel": "attn_res",
    "_k_group_kernel": "linear",
    "_k_group_sum_kernel": "linear",
}


def workload(input_tokens, output_tokens, repeats):
    if min(input_tokens, output_tokens, repeats) < 2 or input_tokens + output_tokens > 4096:
        raise ValueError(
            "Use at least 2 input tokens, output tokens and requests, within the 4096-token context"
        )
    return dict(input_tokens=input_tokens, output_tokens=output_tokens, repeats=repeats)


def phase_counters(text):
    counters = defaultdict(float)
    for line in text.splitlines():
        match = re.fullmatch(
            r"vllm:(request_(?:queue|prefill|decode|inference)_time|time_to_first_token)"
            r"_seconds_(sum|count)(?:\{.*\})?\s+(\S+)",
            line,
        )
        if match:
            counters[match[1] + "_" + match[2]] += float(match[3])
    return dict(counters)


def collect(directory, input_tokens, output_tokens, repeats, *, phases=False):
    settings = workload(input_tokens, output_tokens, repeats)
    save(directory / "workload.json", settings)
    seed = serve.prompt_tokens(" At the station, the engineer recorded the following measurements.")
    tokens = (seed * math.ceil(input_tokens / len(seed)))[:input_tokens]

    def snapshot():
        import urllib.request

        with urllib.request.urlopen(serve.ADDRESS + "/metrics", timeout=10) as response:
            return phase_counters(response.read().decode())

    def request(length, case):
        before = snapshot() if phases and not case.startswith("trace") else None
        row = serve.stream_request(tokens, length, case)
        if before is not None:
            after = snapshot()
            elapsed = {}
            for name in (
                "request_queue_time",
                "request_prefill_time",
                "request_decode_time",
                "request_inference_time",
                "time_to_first_token",
            ):
                delta = after.get(name + "_sum", 0) - before.get(name + "_sum", 0)
                if after.get(name + "_count", 0) - before.get(name + "_count", 0) == 1 and delta >= 0:
                    elapsed[name] = delta
            append(
                directory / "latency.jsonl",
                dict(case=case, seconds=elapsed, client_ttft=row["ttft_s"], before=before, after=after),
            )
        append(directory / "profile-requests.jsonl", row)
        if row["status"] != "pass":
            raise ValueError(f"Invalid {case} response: {row['error']}")
        return row

    request(output_tokens, "warmup")
    for i in range(repeats):
        request(output_tokens, f"timing-{i}")

    # One output token runs prefill and sampling, with no decode iteration.
    # The pinned worker calls profiler.step() BEFORE executing each iteration.
    # Skip the prefill chunks for decode. Verify the actual scheduler annotations
    # before accepting either capture, including after scheduler changes.
    for phase, length, delay in (
        ("prefill", 1, 0),
        ("decode", output_tokens, math.ceil(input_tokens / 512) + 1),
    ):
        serve.call("/start_profile", {"profile_prefix": phase, "delay_iterations": delay})
        try:
            request(length, f"trace-{phase}")
        finally:
            serve.call("/stop_profile", {}, timeout=180)
    result = analyse(directory)
    save(directory / "profile.json", result)
    print(render(result), flush=True)
    return result


def trace_summary(path, phase, expected_tokens):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        events = json.load(stream)["traceEvents"]
    total_tokens = 0
    totals = defaultdict(float)
    calls = defaultdict(int)
    intervals = []
    empty_steps = 0
    launches = []
    scheduled = []
    for event in events:
        if event.get("ph") != "X":
            continue
        name = event.get("name", "")
        if re.search(r"(?:hip|cuda)GraphLaunch", name, re.I):
            launches.append(event.get("ts"))
        step = STEP.fullmatch(name)
        if step and event.get("cat") == "user_annotation":
            ctx, inputs, gen, outputs = map(int, step.groups())
            if (ctx, inputs, gen, outputs) == (0, 0, 0, 0):
                # Stock ROCm workers can perform empty scheduler steps at the
                # end of a request. Never count these as generated tokens.
                empty_steps += 1
                continue
            active, tokens, other, extra = (
                (ctx, inputs, gen, outputs) if phase == "prefill" else (gen, outputs, ctx, inputs)
            )
            if (active, other, extra) != (1, 0, 0) or tokens <= 0:
                raise ValueError(f"Unexpected {phase} scheduler step: {name}")
            total_tokens += tokens
            if "ts" in event and "dur" in event:
                scheduled.append((event["ts"], event["ts"] + event["dur"], tokens))
        if event.get("cat") == "kernel":
            duration = event["dur"]  # Kineto Chrome trace durations are in microseconds.
            if not name or not math.isfinite(duration) or duration < 0:
                raise ValueError(f"Invalid GPU kernel event in {path.name}")
            totals[name] += duration
            calls[name] += 1
            if "ts" in event and math.isfinite(event["ts"]):
                intervals.append((event["ts"], event["ts"] + duration))
    if total_tokens != expected_tokens:
        raise ValueError(f"{phase} trace covers {total_tokens} scheduled tokens, expected {expected_tokens}")
    elapsed = sum(totals.values())
    if elapsed <= 0:
        raise ValueError(f"No timed GPU kernels in {path.name}. Check ROCm PyTorch profiler support.")
    summary = {
        "empty_steps": empty_steps,
        "scheduled_tokens": total_tokens,
        "graph_launches": len(launches),
        "kernel_ms_per_token": elapsed / 1000 / total_tokens,
    }
    summary["scheduled_replays"] = sum(
        any(a <= ts < b for a, b, _ in scheduled) for ts in launches if ts is not None
    )
    summary["scheduled_steps"] = [
        dict(tokens=n, launches=sum(ts is not None and a <= ts < b for ts in launches))
        for a, b, n in sorted(scheduled)
    ]
    if len(intervals) == sum(calls.values()):
        intervals.sort()
        start = right = intervals[0][0]
        gaps = 0.0
        for left, end in intervals:
            gaps += max(0, left - right)
            right = max(end, right)
        span = right - start
        if span > 0:
            summary.update(
                kernel_span_ms=span / 1000, uncovered_ms=gaps / 1000, uncovered_pct=100 * gaps / span
            )
    summary["kernels"] = [
        {
            "name": name,
            "operation": category(name),
            "calls": calls[name],
            "total_ms": totals[name] / 1000,
            "share_pct": 100 * totals[name] / elapsed,
        }
        for name in sorted(totals, key=lambda n: (-totals[n], n))
    ]
    return summary


def kernel_table(path, phase, expected_tokens):
    return trace_summary(path, phase, expected_tokens)["kernels"]


def analyse(directory):
    settings = workload(**read(directory / "workload.json"))
    requests = rows(directory / "profile-requests.jsonl")
    n, length, count = settings["input_tokens"], settings["output_tokens"], settings["repeats"]
    expected = {
        "warmup": length,
        **{f"timing-{i}": length for i in range(count)},
        "trace-prefill": 1,
        "trace-decode": length,
    }
    if len(requests) != len(expected) or {r["prompt_id"] for r in requests} != expected.keys():
        raise ValueError("Incomplete or duplicated profiling requests")
    rates = {"prefill": [], "decode": []}
    for r in requests:
        if (
            r["status"] != "pass"
            or r["input_tokens"] != n
            or r["output_tokens"] != expected[r["prompt_id"]]
            or r["prompt_token_ids"] != requests[0]["prompt_token_ids"]
        ):
            raise ValueError(f"Failed or mismatched request {r['prompt_id']}")
        if r["prompt_id"].startswith("timing-"):
            if r["first_event_tokens"] != 1 or any(
                not t or not math.isfinite(t) or t <= 0 for t in (r["ttft_s"], r["tpot_s"])
            ):
                raise ValueError("Timing requires a distinct first token and positive streaming intervals")
            rates["prefill"].append(n / r["ttft_s"])
            rates["decode"].append(1 / r["tpot_s"])
    phases = {}
    for phase, expected_tokens in (("prefill", n), ("decode", length - 1)):
        traces = [
            p
            for p in (directory / "traces").glob(f"{phase}_*.pt.trace.json*")
            if p.name.endswith((".pt.trace.json", ".pt.trace.json.gz"))
        ]
        if len(traces) != 1:
            raise ValueError(f"Expected one TP1 worker trace for {phase}, found {len(traces)}")
        phases[phase] = {
            "tokens_per_s": statistics.median(rates[phase]),
            "trace": traces[0].name,
            **trace_summary(traces[0], phase, expected_tokens),
        }
    return {**settings, "phases": phases}


def render(result):
    lines = [
        f"Warm TP1, concurrency 1, {result['input_tokens']} in / {result['output_tokens']} out. "
        f"Median of {result['repeats']} untraced requests."
    ]
    for phase in ("prefill", "decode"):
        data = result["phases"][phase]
        metric = (
            "prompt tokens / time to first token"
            if phase == "prefill"
            else "tokens after first / streaming interval"
        )
        lines += [
            "",
            f"{phase.upper()}  {data['tokens_per_s']:.1f} tokens/s ({metric})",
            "  GPU share   Total ms    Calls  Operation and kernel",
        ]
        for row in data["kernels"][:5]:
            source = KERNEL_FILES.get(row["name"].removesuffix(".kd"))
            location = f"  (vllm_cdna2/models/inkling2/backend/ops/{source}.py)" if source else ""
            lines.append(
                f"  {row['share_pct']:7.1f}% {row['total_ms']:10.2f} {row['calls']:8d}  "
                f"{row['operation']}  {row['name']}{location}"
            )
        if "uncovered_pct" in data:
            lines.append(
                f"  Gaps between recorded kernels cover {data['uncovered_pct']:.1f}% of the "
                "traced interval. This includes any profiler or scheduling overhead."
            )
    lines += [
        "",
        "Investigate the largest GPU-time contributor in each phase first. Shares use summed "
        "kernel durations and can include overlapping work. TTFT includes scheduling and transport.",
    ]
    return "\n".join(lines)


def one_token_tail(phases, counts, inputs, outputs, repeats):
    """Classify the pinned worker's one-token extension without changing the strict gate."""
    if inputs <= 512 or inputs % 512 != 1:
        return False
    a, b = phases["prefill"], phases["decode"]
    tail = [dict(tokens=512, launches=0)] * (inputs // 512) + [dict(tokens=1, launches=1)]
    # Warmup, all timed requests and both trace requests have a prefill.
    expected = (repeats + 2) * (outputs - 1) + repeats + 3
    return (
        a["scheduled_steps"] == tail
        and a["graph_launches"] == a["scheduled_replays"] == 1
        and b["scheduled_steps"] == [dict(tokens=1, launches=1)] * (outputs - 1)
        and b["graph_launches"] == b["scheduled_replays"] == outputs - 1
        and counts == {"1": expected}
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    run = subs.add_parser("run", help="Start a dedicated server, warm up, measure and trace")
    run.add_argument("--checkpoint", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True, help="New or empty evidence directory")
    run.add_argument("--phase-counters", action="store_true")
    run.add_argument("--input-tokens", type=int, default=512)
    run.add_argument("--output-tokens", type=int, default=32)
    run.add_argument("--requests", type=int, default=3)
    run.add_argument("--mode", choices=("eager", "decode-graph"), default="eager")
    subs.add_parser("report", help="Rebuild the ranking from raw traces on CPU").add_argument(
        "directory", type=Path
    )
    args = parser.parse_args()
    if args.action == "report":
        print(render(analyse(args.directory)))
        return
    workload(args.input_tokens, args.output_tokens, args.requests)
    checkpoint = args.checkpoint.resolve()
    errors = checkpoint_check(checkpoint, hash_weights=True)
    if errors:
        parser.error(f"Incomplete or changed local Mini checkpoint: {errors}")
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error(f"Choose a new or empty evidence directory: {args.output}")
    (args.output / "traces").mkdir()  # Exclusive reservation, also for an empty bind mount.
    from vllm_cdna2.runtime import build_identity

    trial = dict(
        runtime="plugin",
        tp=1,
        mode=args.mode,
        prefix_cache=False,
        checkpoint=str(checkpoint),
        shape=model_shape(models()[MINI]),
        **build_identity(),
    )
    save(args.output / "config.json", trial)
    with serve.serving(trial, args.output, profile=True) as dispatch:
        log = args.output / "logs/server.log"
        offset = log.stat().st_size
        result = collect(
            args.output, args.input_tokens, args.output_tokens, args.requests, phases=args.phase_counters
        )
        if args.mode == "decode-graph":
            # Runtime metrics are periodic. Wait outside all measured requests.
            expected = (args.requests + 2) * (args.output_tokens - 1)
            for _ in range(12):
                counts = serve.graph_counts(log.read_bytes()[offset:].decode(errors="replace"))
                if counts.get("1", 0) >= expected:
                    break
                time.sleep(1)
            phases = result["phases"]
            verified = (
                counts.get("1", 0) >= expected
                and not phases["prefill"]["graph_launches"]
                and phases["decode"]["graph_launches"]
                == phases["decode"]["scheduled_replays"]
                == args.output_tokens - 1
            )
            dispatch.update(
                full_graph_counts=counts,
                graph_replay_verified=verified,
                one_token_prefill_tail=one_token_tail(
                    phases, counts, args.input_tokens, args.output_tokens, args.requests
                ),
            )
            save(args.output / "dispatch.json", dispatch)
            if not verified:
                raise ValueError("Inspect FULL statistics and graph launch trace")


if __name__ == "__main__":
    main()
