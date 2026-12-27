"""Compare Nano layer-zero decode reductions on identical locked BF16 operands."""

import argparse
import os
from pathlib import Path
from statistics import median

import torch

from vllm_cdna2.io import read, save, sha
from vllm_cdna2.models.mistral5_nano import layer0_probe, layer0_study, qualification
from vllm_cdna2.models.mistral5_nano.gdp_probe import difference
from vllm_cdna2.models.mistral5_nano.nano_full import CASES, require
from vllm_cdna2.models.mistral5_nano.weights import precise_bf16

KEYS = ("wq", "wk", "wv")
STEPS = 8


def reduce_cpu(x, weight, *, parallel):
    """FP32 emulations of ordered_mv and parallel_mv, before output rounding."""
    require(
        type(parallel) is bool
        and x.shape == (1, 3072)
        and weight.ndim == 2
        and len(weight) > 0
        and weight.shape[1] == 3072
        and x.dtype == weight.dtype == torch.bfloat16
        and x.device.type == weight.device.type == "cpu",
        "Expected one CPU BF16 decode row",
    )
    width = 256 if parallel else 8
    products = weight.float() * x.float()
    lanes = torch.zeros((len(weight), width), dtype=torch.float32)
    for block in products.split(width, dim=1):
        lanes.add_(block)
    if not parallel:
        # ordered_mv pairs low and high halves before the adjacent pairs.
        lanes = lanes[:, :4] + lanes[:, 4:]
    while lanes.shape[1] > 1:
        lanes = lanes[:, ::2] + lanes[:, 1::2]
    require(torch.isfinite(lanes).all(), "Non-finite projection")
    return lanes.T.contiguous()


def rounding(x, weight, control, candidate):
    """Check disputed BF16 outputs against the FP64 dot rounded through FP32."""
    changed = control.view(torch.int16) != candidate.view(torch.int16)
    if not changed.any():
        return dict(ordered=0, parallel=0, neither=0)
    ref = precise_bf16(x[None], weight[changed])[0].view(torch.int16)
    ordered = control[changed].view(torch.int16) == ref
    parallel = candidate[changed].view(torch.int16) == ref
    return dict(
        ordered=int(ordered.sum()), parallel=int(parallel.sum()), neither=int((~(ordered | parallel)).sum())
    )


def isolate(raw, embeddings, prompt_size, control, candidate, selected):
    """Replay the same prefill and substitute just one captured BF16 projection."""
    index = 0

    def project(x, weight, key):
        nonlocal index
        step, part = divmod(index, len(KEYS))
        require(key == KEYS[part] and step < STEPS, "Unexpected isolation dispatch")
        pos = prompt_size + step
        require(difference(x[0], control[pos]["x"])["unequal"] == 0, "Changed isolation input")
        index += 1
        source = candidate if key == selected else control
        return source[pos][key][None]

    rows, _ = layer0_probe.capture(raw, embeddings, prompt_size, "ordered", decode_project=project)
    require(index == STEPS * len(KEYS), "Missing isolation projection")
    require(not any(layer0_probe.compare_rows(control[:prompt_size], rows[:prompt_size])), "Prefill drift")
    return [
        {k: difference(a[k], b[k]) for k in ("memory", "readout", "residual")}
        for a, b in zip(control[prompt_size:], rows[prompt_size:], strict=True)
    ]


def compare_case(raw, embeddings, prompt_size, *, device):
    require(len(embeddings) == prompt_size + STEPS and prompt_size > 0, "Incomplete history")
    captures = []
    accumulators = []
    weights = {}
    if device:
        from vllm_cdna2.models.mistral5_nano.decode_gemv import project_fp32

        weights = {k: raw[layer0_probe.ATTN + k + ".weight"].cuda() for k in KEYS}

    for parallel in (False, True):
        snapshots = []

        def project(x, weight, key):
            require(key == KEYS[len(snapshots) % len(KEYS)], "Unexpected projection order")
            expected = reduce_cpu(x, weight, parallel=parallel)
            if device:
                actual = project_fp32(x.cuda(), weights[key], parallel=parallel)
                require(difference(expected, actual)["unequal"] == 0, f"GPU reduction differs for {key}")
                require(
                    difference(expected.bfloat16(), actual.bfloat16())["unequal"] == 0,
                    f"GPU rounding differs for {key}",
                )
            snapshots.append(expected)
            return expected.bfloat16()

        rows, _ = layer0_probe.capture(raw, embeddings, prompt_size, "ordered", decode_project=project)
        require(len(snapshots) == STEPS * len(KEYS), "Missing decode projections")
        captures.append(rows)
        accumulators.append(snapshots)

    control, candidate = captures
    require(
        not any(layer0_probe.compare_rows(control[:prompt_size], candidate[:prompt_size])), "Prefill drift"
    )
    report = []
    for i, (a, b) in enumerate(zip(control[prompt_size:], candidate[prompt_size:], strict=True)):
        require(difference(a["x"], b["x"])["unequal"] == 0, "Changed projection input")
        row = {k: difference(a[k], b[k]) for k in (*KEYS, "history", "memory", "readout", "residual")}
        for j, key in enumerate(KEYS):
            index = i * len(KEYS) + j
            row[key + "_fp32"] = difference(accumulators[0][index], accumulators[1][index])
            row[key]["rounding"] = rounding(a["x"], raw[layer0_probe.ATTN + key + ".weight"], a[key], b[key])
        report.append(row)
    isolated = {k: isolate(raw, embeddings, prompt_size, control, candidate, k) for k in KEYS}
    return dict(combined=report, isolated=isolated), control[prompt_size]["x"][None]


def check_query_screen(cases):
    """Only time Q if the CPU isolation result holds for every replayed input."""
    require(set(cases) == set(qualification.TIMED), "Missing query control")
    for case in cases.values():
        combined = case["combined"]
        isolated = case["isolated"]["wq"]
        require(len(combined) == len(isolated) == STEPS, "Incomplete query replay")
        for row, single in zip(combined, isolated, strict=True):
            query = row["wq"]
            require(query["rounding"]["parallel"] == query["unequal"], "Unexplained query rounding")
            for key in ("memory", "readout", "residual"):
                require(single[key]["unequal"] == 0, f"Isolated query changed {key}")


def time_projection(x, weight):
    """Diagnostic warm-weight latency including the same BF16 cast in both arms."""
    from vllm_cdna2.models.mistral5_nano.decode_gemv import project_fp32

    x, weight = x.cuda(), weight.cuda()

    def run(parallel):
        return project_fp32(x, weight, parallel=parallel).bfloat16()

    control = run(False)
    run(True)
    torch.cuda.synchronize()
    arms = []
    for parallel in (False, True, True, False):
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        times = []
        for _ in range(7):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(32):
                run(parallel)
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end) * 1000 / 32)
        require(all(0 < t < float("inf") for t in times), "Invalid event time")
        peak = torch.cuda.max_memory_allocated()
        arms.append(
            dict(
                parallel=parallel,
                median_us=median(times),
                min_us=min(times),
                max_us=max(times),
                peak_bytes=peak,
                extra_bytes=peak - base,
            )
        )
    require(difference(control, run(False))["unequal"] == 0, "Ordered rollback failed")
    return arms


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("kit", type=Path)
    parser.add_argument("identity", type=Path)
    parser.add_argument("identity_sha256")
    parser.add_argument("output", type=Path)
    parser.add_argument("--mi210", action="store_true")
    args = parser.parse_args()
    require(not args.output.exists(), "Use a fresh private output path")
    require(sha(args.identity) == args.identity_sha256, "Changed checkpoint receipt")
    identity = read(args.identity)
    _, reference = qualification.worker_inputs(args.kit, args.model, identity)
    plan = read(args.kit / "nano-plan.json")
    torch.set_num_threads(1)
    if args.mi210:
        require(
            os.environ.get("SLURM_JOB_PARTITION") == "MI210"
            and os.environ.get("SLURM_JOB_ID")
            and torch.version.hip
            and torch.cuda.device_count() == 1
            and "MI210" in torch.cuda.get_device_name(0),
            "Expected one allocated MI210",
        )
    result = dict(diagnostic_only=True, revision=identity["revision"], device=args.mi210, cases={})
    timing_inputs = {}
    for case in qualification.TIMED:
        prompt = CASES[case][1]
        ids = prompt + reference[case]["tokens"][:STEPS]
        raw, embeddings, _ = layer0_study.inputs(args.model, plan, ids)
        rows, x = compare_case(raw, embeddings, len(prompt), device=args.mi210)
        result["cases"][case] = rows
        timing_inputs[case] = x
    if args.mi210:
        check_query_screen(result["cases"])
        result["timing"] = {
            case: {"wq": time_projection(x, raw[layer0_probe.ATTN + "wq.weight"])}
            for case, x in timing_inputs.items()
        }
    qualification.worker_inputs(args.kit, args.model, identity)
    save(args.output, result)


if __name__ == "__main__":
    main()
