"""One MI210, direct eager full decode. Isolated servers in both orders."""

import argparse
import math
from pathlib import Path
from statistics import median

from scripts.mini_q8_quality import FENCE, require
from vllm_cdna2 import serve
from vllm_cdna2.catalog import MINI, checkpoint_check, model_shape, models
from vllm_cdna2.io import append, digest, read, rows, save
from vllm_cdna2.runtime import build_identity, site_hash

LENGTHS = (256, 2048, 3968)
CAP = 64
ORDERS = (("native", "q8"), ("q8", "native"))
REPEATS = 3


def install(model, config, root):
    """Count dispatches in memory. Flush only on separate 32-token fences."""
    import torch

    from scripts.mini_native import launch, receipts
    from scripts.mini_reader_device import identity
    from vllm_cdna2.models.inkling2.backend import attention

    identity()
    arm = read(root / "arm.json")
    require(
        arm in ORDERS[0]
        and config.model_config.enforce_eager
        and config.parallel_config.tensor_parallel_size == 1
        and not config.cache_config.enable_prefix_caching
        and config.speculative_config is None
        and config.scheduler_config.max_num_seqs == 1,
        "Expected target-only eager TP1",
    )
    original = attention.rel_decode_attention
    prefill = attention.gated_rel_attention
    record = receipts(root)
    counts = dict(native=0, q8=0)
    codes = set()
    fences = 0

    def decode(q, k, v, bias, gate, sinks, out, **kw):
        if kw["is_local"] or kw["num_actual_tokens"] != 1:
            return original(q, k, v, bias, gate, sinks, out, **kw)
        if arm == "native":
            original(q, k, v, bias, gate, sinks, out, **kw)
        else:
            pair = launch(q, k, v, bias, gate, sinks, out, kw)
            codes.add(tuple(record(pair)))
        counts[arm] += 1

    def prompt(*args, **kw):
        nonlocal fences
        prefill(*args, **kw)
        if kw["window"] == -1 and kw["num_actual_tokens"] == len(FENCE):
            fences += 1
            if fences % 8 == 0:
                append(
                    root / "counts.jsonl",
                    dict(**counts, codes=sorted(codes), peak=torch.cuda.max_memory_allocated()),
                )

    attention.rel_decode_attention = decode
    attention.gated_rel_attention = prompt


def validate_count(arm, before, after):
    for key in ORDERS[0]:
        expected = (CAP - 1) * 8 if key == arm else 0
        require(after[key] - before[key] == expected, "Unexpected full decode count")
    require(bool(after["codes"]) == (arm == "q8"), "Missing native dispatch proof")


def measure(stream):
    require(
        stream["status"] == "pass"
        and stream["finish_reason"] == "length"
        and stream["output_tokens"] == stream["token_events"] == CAP
        and stream["first_event_tokens"] == 1,
        "Expected fixed single-token stream",
    )
    elapsed = stream["end"] - stream["start"]
    decode = stream["last"] - stream["first"]
    ttft = stream["ttft_s"]
    require(
        all(math.isfinite(x) and x > 0 for x in (elapsed, decode, ttft)) and elapsed >= decode + ttft,
        "Invalid stream timing",
    )
    return dict(
        ttft_ms=ttft * 1000,
        decode_tps=(CAP - 1) / decode,
        total_tps=CAP / elapsed,
        output=digest(stream["output_token_ids"]),
        prompt=digest(stream["prompt_token_ids"]),
    )


def fence(root):
    previous = len(rows(root / "counts.jsonl"))
    serve.greedy_batch([FENCE], max_tokens=1)
    data = rows(root / "counts.jsonl")
    require(len(data) == previous + 1, "Missing worker fence")
    return data[-1]


def bench(root, trial, arm, reverse, controls):
    root.mkdir()
    save(root / "arm.json", arm)
    order = LENGTHS[::-1] if reverse else LENGTHS
    result = []
    with serve.serving(trial, root) as dispatch:
        require(
            dispatch["method"] == "none" and dispatch["workers"][0]["site_sha256"] == site_hash(),
            "Wrong worker",
        )
        lines = [
            f"Batch {i} contains {i + 7} units. Inspect the records and report the last batch."
            for i in range(500)
        ]
        tokens = serve.prompt_tokens("\n".join(lines))
        require(len(tokens) >= max(LENGTHS), "Short benchmark prompt")
        before = fence(root)
        for rep in range(REPEATS + 1):
            for length in order:
                stream = serve.stream_request(tokens[:length], CAP, f"{rep}-{length}", timeout=420)
                item = measure(stream)
                after = fence(root)
                validate_count(arm, before, after)
                before = after
                signature = (item["prompt"], item["output"])
                require(
                    controls.setdefault(length, signature) == signature, "Changed greedy output or prompt"
                )
                row = dict(length=length, rep=rep, arm=arm, peak=after["peak"], **item)
                append(root / "measurements.jsonl", row)
                if rep:
                    result.append(row)
    return result


def summarize(results):
    summary = {}
    for length in LENGTHS:
        group = [r for r in results if r["length"] == length]
        require(len(group) == REPEATS and {r["rep"] for r in group} == set(range(1, REPEATS + 1)), "Coverage")
        summary[str(length)] = {}
        for key in ("ttft_ms", "decode_tps", "total_tps"):
            vals = [r[key] for r in group]
            summary[str(length)][key] = [min(vals), median(vals), max(vals)]
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    args.root.mkdir()
    require(not checkpoint_check(args.checkpoint, hash_weights=True), "Checkpoint identity")
    trial = dict(
        runtime="plugin",
        tp=1,
        mode="eager",
        checkpoint=str(args.checkpoint),
        prefix_cache=False,
        max_seqs=1,
        chunk_budget=512,
        shape=model_shape(models()[MINI]),
        **build_identity(),
    )
    save(args.root / "trial.json", trial)
    controls = {}
    for i, order in enumerate(ORDERS):
        for arm in order:
            root = args.root / f"{i}-{arm}"
            result = bench(root, trial, arm, bool(i), controls)
            summary = summarize(result)
            save(root / "summary.json", summary)
            print(i, arm, summary, flush=True)
    print("Both orders and rollback complete")


if __name__ == "__main__":
    main()
