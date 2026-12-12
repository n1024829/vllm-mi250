"""Compare greedy Mini with and without DFlash2 on one isolated gfx90a worker."""
import argparse
import math
import re
import statistics
import urllib.request
from pathlib import Path

from . import bench, serve
from .dflash import CAP, CAPTURE, TOKENS, VOCAB, verify_draft
from .io import append, read, save
from .models import MINI, checkpoint_check, model_shape, models
from .runtime import runtime

COUNTERS = {"steps": "drafts", "proposed": "draft_tokens",
            "accepted": "accepted_tokens", "verified": "verified_tokens"}


def metrics(text, speculative):
    names = {f"vllm:request_{phase}_time_seconds_{kind}": f"{phase}_{kind}"
             for phase in ("prefill", "decode") for kind in ("sum", "count")}
    if speculative:
        names.update({f"vllm:spec_decode_num_{name}_total": key for key, name in COUNTERS.items()})
    result = {}
    for line in text.splitlines():
        match = re.fullmatch(r'(vllm:\w+)(?:\{.*\})?\s+(\S+)', line)
        if match and match[1] in names:
            key, value = names[match[1]], float(match[2])
            if (key in result or not math.isfinite(value) or value < 0
                    or (not key.endswith("_sum") and not value.is_integer())):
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
    d = {k: after[k] - value for k, value in before.items()}
    if any(d[phase + "_count"] != count or d[phase + "_sum"] <= 0 for phase in ("prefill", "decode")):
        raise ValueError("Request count or phase timing mismatch")
    if speculative:
        if not (0 < d["steps"] <= d["proposed"] <= TOKENS * d["steps"]
                and 0 <= d["accepted"] <= d["verified"] <= d["proposed"] and d["verified"] > 0):
            raise ValueError("Missing or inconsistent DFlash2 counters")
    return d


def compare(control, candidate):
    if not control or len(control) != len(candidate):
        raise ValueError("Unpaired Mini requests")
    ratios, mismatches = [], []
    for a, b in zip(control, candidate, strict=True):
        if (not all(bench.complete(row) and bench.valid_stream(row) for row in (a, b))
                or any(a[k] != b[k] for k in ("engine", "block", "prompt_token_ids"))):
            raise ValueError("Invalid or mismatched Mini streams")
        for pos, (left, right) in enumerate(zip(a["output_token_ids"], b["output_token_ids"], strict=True)):
            if left != right:
                mismatches.append(dict(engine=a["engine"], block=a["block"], position=pos,
                                       expected=left, observed=right))
                break
        ratios.append(a["tpot_s"] / b["tpot_s"])
    return dict(greedy_parity=not mismatches, first_divergences=mismatches,
                paired_decode_speedup=statistics.median(ratios) if not mismatches else None)


def measure(trial, directory, index, blocks):
    directory.mkdir()
    speculative = "draft" in trial
    save(directory / "trial.json", trial)
    with serve.serving(trial, directory, engine=index):
        if speculative:
            evidence = read(directory / "draft.json")
            if evidence != dict(speculator="MiniDFlashSpeculator", model="DFlash2Qwen3ForCausalLM",
                                capture=list(CAPTURE), vocab=VOCAB, post_softcap=CAP,
                                embedding_norm="Inkling2RMSNorm", steps=TOKENS):
                raise ValueError("Unexpected Mini DFlash2 dispatch")
        seed = serve.prompt_tokens(bench.PROMPTS[index])
        tokens = (seed * math.ceil(1024 / len(seed)))[:1024]
        rows = []
        for block in range(-3, blocks):
            if block == 0:
                log = directory / "logs/server.log"
                if trial["mode"] == "decode-graph":
                    offset = log.stat().st_size
                before = scrape(directory, "before", speculative)
            row = serve.stream_request(tokens, 128, f"{index}-{block}")
            row.update(engine=index, block=block, concurrency=1)
            append(directory / ("warmups.jsonl" if block < 0 else "requests.jsonl"), row)
            if not bench.complete(row) or not bench.valid_stream(row):
                raise ValueError(f"Incomplete stream at {directory} block {block}")
            if block >= 0:
                rows.append(row)
        after = scrape(directory, "after", speculative)
        changes = delta(before, after, blocks, speculative)
        save(directory / "counters.json", changes)
    if trial["mode"] == "decode-graph":
        counts = serve.graph_counts(log.read_bytes()[offset:].decode(errors="replace"))
        width = str(TOKENS + 1 if speculative else 1)
        save(directory / "graphs.json", dict(full_counts=counts, target_width=int(width)))
        if counts.get(width, 0) < blocks:
            raise ValueError("Missing FULL target replay evidence for the measured graph run")
    return rows, changes


def run(directory, checkpoint, draft, blocks, mode="eager"):
    if blocks < 1:
        raise ValueError("Expected at least one measured request per engine")
    if errors := checkpoint_check(checkpoint, hash_weights=True):
        raise ValueError(f"Mini verification failed: {errors}")
    lock = verify_draft(draft)
    directory.mkdir(parents=True, exist_ok=False)
    target = models()[MINI]
    trial = dict(checkpoint=str(checkpoint), runtime="plugin", tp=1, mode=mode, prefix_cache=False,
                 model=MINI, revision=target["revision"], shape=model_shape(target),
                 image=runtime()["stock_image"], **bench.build_identity())
    save(directory / "draft-lock.json", lock)
    data = {"control": [], "dflash2": []}
    counters = {arm: [] for arm in data}
    for index, order in enumerate((("control", "dflash2"), ("dflash2", "control"))):
        for arm in order:
            config = dict(trial, draft=str(draft)) if arm == "dflash2" else trial
            print(f"Starting {arm} for prompt {index}", flush=True)
            rows, counts = measure(config, directory / f"{arm}-{index}", index, blocks)
            data[arm].extend(rows)
            counters[arm].append(counts)
    result = compare(data["control"], data["dflash2"])
    for arm, rows in data.items():
        totals = {k: sum(c[k] for c in counters[arm]) for k in counters[arm][0]}
        result[arm] = dict(counters=totals, median_decode_tps=statistics.median(1 / r["tpot_s"] for r in rows),
                           median_ttft_s=statistics.median(r["ttft_s"] for r in rows),
                           mean_prefill_s=totals["prefill_sum"] / len(rows),
                           mean_decode_s=totals["decode_sum"] / len(rows))
    stats = result["dflash2"]["counters"]
    result.update(diagnostic=True, mode=mode, acceptance=stats["accepted"] / stats["proposed"],
                  accepted_per_step=stats["accepted"] / stats["steps"])
    save(directory / "result.json", result)
    print(result)
    if not result["greedy_parity"] or not stats["accepted"]:
        raise ValueError("DFlash2 diverged or accepted no tokens. Inspect result.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path("/model"))
    parser.add_argument("--draft", type=Path, default=Path("/draft"))
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--mode", choices=("eager", "decode-graph"), default="eager")
    args = parser.parse_args()
    run(args.output, args.checkpoint.resolve(), args.draft.resolve(), args.blocks, args.mode)
