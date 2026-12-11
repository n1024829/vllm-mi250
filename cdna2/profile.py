"""Profile warm, serial Mini requests in a dedicated vLLM server on gfx90a."""
import argparse
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path
import re
import statistics

from . import serve
from .io import append, read, rows, save
from .models import MINI, checkpoint_check, model_shape, models
from .trace import category

# vLLM 0.35.0 GPUWorker.annotate_profile, detailed_trace_annotation=False.
STEP = re.compile(r"execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)")
KERNEL_FILES = {
    "_quantize_rows": "cdna2", "_grouped_mm": "cdna2",
    "_rel_attention_kernel": "attention", "_split_combine_kernel": "attention",
    "_gate_sink_kernel": "attention", "_log_scaling_tau_kernel": "attention",
    "_attn_res_row_kernel": "attn_res", "_k_group_kernel": "linear",
    "_k_group_sum_kernel": "linear",
}


def workload(input_tokens, output_tokens, repeats):
    if min(input_tokens, output_tokens, repeats) < 2 or input_tokens + output_tokens > 4096:
        raise ValueError("Use at least 2 input tokens, output tokens and requests, within the 4096-token context")
    return dict(input_tokens=input_tokens, output_tokens=output_tokens, repeats=repeats)


def collect(directory, input_tokens, output_tokens, repeats):
    settings = workload(input_tokens, output_tokens, repeats)
    save(directory / "workload.json", settings)
    seed = serve.prompt_tokens(" At the station, the engineer recorded the following measurements.")
    tokens = (seed * math.ceil(input_tokens / len(seed)))[:input_tokens]

    def request(length, case):
        row = serve.stream_request(tokens, length, case)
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
    for phase, length, delay in (("prefill", 1, 0),
                                 ("decode", output_tokens, math.ceil(input_tokens / 512) + 1)):
        serve.call("/start_profile", {"profile_prefix": phase, "delay_iterations": delay})
        try:
            request(length, f"trace-{phase}")
        finally:
            serve.call("/stop_profile", {}, timeout=180)
    result = analyse(directory)
    save(directory / "profile.json", result)
    print(render(result), flush=True)
    return result


def kernel_table(path, phase, expected_tokens):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        events = json.load(stream)["traceEvents"]
    total_tokens = 0
    totals = defaultdict(float)
    calls = defaultdict(int)
    for event in events:
        if event.get("ph") != "X":
            continue
        name = event.get("name", "")
        step = STEP.fullmatch(name)
        if step and event.get("cat") == "user_annotation":
            ctx, inputs, gen, outputs = map(int, step.groups())
            active, tokens, other, extra = ((ctx, inputs, gen, outputs) if phase == "prefill"
                                            else (gen, outputs, ctx, inputs))
            if (active, other, extra) != (1, 0, 0) or tokens <= 0:
                raise ValueError(f"Unexpected {phase} scheduler step: {name}")
            total_tokens += tokens
        if event.get("cat") == "kernel":
            duration = event["dur"]  # Kineto Chrome trace durations are in microseconds.
            if not name or not math.isfinite(duration) or duration < 0:
                raise ValueError(f"Invalid GPU kernel event in {path.name}")
            totals[name] += duration
            calls[name] += 1
    if total_tokens != expected_tokens:
        raise ValueError(f"{phase} trace covers {total_tokens} scheduled tokens, expected {expected_tokens}")
    elapsed = sum(totals.values())
    if elapsed <= 0:
        raise ValueError(f"No timed GPU kernels in {path.name}. Check ROCm PyTorch profiler support.")
    return [{"name": name, "operation": category(name), "calls": calls[name],
             "total_ms": totals[name] / 1000, "share_pct": 100 * totals[name] / elapsed}
            for name in sorted(totals, key=lambda n: (-totals[n], n))]


def analyse(directory):
    settings = workload(**read(directory / "workload.json"))
    requests = rows(directory / "profile-requests.jsonl")
    n, length, count = settings["input_tokens"], settings["output_tokens"], settings["repeats"]
    expected = {"warmup": length, **{f"timing-{i}": length for i in range(count)},
                "trace-prefill": 1, "trace-decode": length}
    if len(requests) != len(expected) or {r["prompt_id"] for r in requests} != expected.keys():
        raise ValueError("Incomplete or duplicated profiling requests")
    rates = {"prefill": [], "decode": []}
    for r in requests:
        if (r["status"] != "pass" or r["input_tokens"] != n or r["output_tokens"] != expected[r["prompt_id"]]
                or r["prompt_token_ids"] != requests[0]["prompt_token_ids"]):
            raise ValueError(f"Failed or mismatched request {r['prompt_id']}")
        if r["prompt_id"].startswith("timing-"):
            if r["first_event_tokens"] != 1 or any(
                    not t or not math.isfinite(t) or t <= 0 for t in (r["ttft_s"], r["tpot_s"])):
                raise ValueError("Timing requires a distinct first token and positive streaming intervals")
            rates["prefill"].append(n / r["ttft_s"])
            rates["decode"].append(1 / r["tpot_s"])
    phases = {}
    for phase, expected_tokens in (("prefill", n), ("decode", length - 1)):
        traces = [p for p in (directory / "traces").glob(f"{phase}_*.pt.trace.json*")
                  if p.name.endswith((".pt.trace.json", ".pt.trace.json.gz"))]
        if len(traces) != 1:
            raise ValueError(f"Expected one TP1 worker trace for {phase}, found {len(traces)}")
        phases[phase] = {"tokens_per_s": statistics.median(rates[phase]),
                         "scheduled_tokens": expected_tokens, "trace": traces[0].name,
                         "kernels": kernel_table(traces[0], phase, expected_tokens)}
    return {**settings, "phases": phases}


def render(result):
    lines = [f"Warm TP1, concurrency 1, {result['input_tokens']} in / {result['output_tokens']} out. "
             f"Median of {result['repeats']} untraced requests."]
    for phase in ("prefill", "decode"):
        data = result["phases"][phase]
        metric = "prompt tokens / time to first token" if phase == "prefill" else "tokens after first / streaming interval"
        lines += ["", f"{phase.upper()}  {data['tokens_per_s']:.1f} tokens/s ({metric})",
                  "  GPU share   Total ms    Calls  Operation and kernel"]
        for row in data["kernels"][:5]:
            source = KERNEL_FILES.get(row["name"])
            location = f"  (cdna2_inkling/ops/{source}.py)" if source else ""
            lines.append(f"  {row['share_pct']:7.1f}% {row['total_ms']:10.2f} {row['calls']:8d}  "
                         f"{row['operation']}  {row['name']}{location}")
    lines += ["", "Investigate the largest GPU-time contributor in each phase first. Shares use summed "
              "kernel durations and can include overlapping work. TTFT includes scheduling and transport."]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    run = subs.add_parser("run", help="Start a dedicated server, warm up, measure and trace")
    run.add_argument("--checkpoint", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True, help="New or empty evidence directory")
    run.add_argument("--input-tokens", type=int, default=512)
    run.add_argument("--output-tokens", type=int, default=32)
    run.add_argument("--requests", type=int, default=3)
    subs.add_parser("report", help="Rebuild the ranking from raw traces on CPU").add_argument("directory", type=Path)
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
    trial = dict(runtime="plugin", tp=1, checkpoint=str(checkpoint), shape=model_shape(models()[MINI]))
    with serve.serving(trial, args.output, profile=True):
        collect(args.output, args.input_tokens, args.output_tokens, args.requests)


if __name__ == "__main__":
    main()
