"""Coarse single-user prefill scan. Vary only the scheduler budget within each sweep."""
import argparse
import math
from pathlib import Path
from statistics import median

from cdna2 import bench, serve
from cdna2.io import digest, read, save
from cdna2.models import MINI, model_shape, models

BUDGETS = (512, 8192, 2048, 4096, 1024)
UPPER = (8192, 16384)
GENERATE = 32


def profile(budget, upper):
    if type(budget) is not int or budget not in (UPPER if upper else BUDGETS):
        raise ValueError("Unknown budget for this sweep")
    trial = dict(runtime="plugin", checkpoint="/model", shape=model_shape(models()[MINI]),
                 tp=1, prefix_cache=False, api_validation=True, mode="decode-graph",
                 max_seqs=1, chunk_budget=budget)
    return trial, 16512 if upper else 8320


def schedule(upper):
    lengths = (1024, 16384 if upper else 8192)
    for block in range(-1, 3):
        for length in (lengths if block % 2 else reversed(lengths)):
            yield block, length


def measure(prompt, block):
    row = serve.stream_request(prompt, GENERATE, f"prefill-{len(prompt)}-{block}", timeout=180)
    count = row["output_tokens"]
    if not (row["status"] == "pass" and row["done"] and row["error"] is None
            and row["finish_reason"] == "length" and row["first_event_tokens"] == 1
            and 2 <= row["token_events"] <= GENERATE and row["prompt_token_ids"] == prompt
            and len(prompt) == row["input_tokens"] and count == len(row["output_token_ids"]) == GENERATE
            and row["start"] < row["first"] < row["last"] <= row["end"] < math.inf
            and math.isclose(row["ttft_s"], row["first"] - row["start"])
            and math.isclose(row["tpot_s"] * (count - 1), row["last"] - row["first"])):
        raise ValueError("Invalid prefill stream")
    return dict(phase="warmup" if block < 0 else "measured", block=block, prompt_tokens=len(prompt),
                prompt_sha256=digest(prompt), generated=count, generated_sha256=digest(row["output_token_ids"]),
                ttft_s=row["ttft_s"], tpot_s=row["tpot_s"], elapsed=row["end"] - row["start"],
                token_events=row["token_events"])


def validate(r):
    upper = r["length"] == 16512
    trial, length = profile(r["chunk_budget"], upper)
    if (r["length"] != length or not r["diagnostic"] or r["prefix_cache"] is not False
            or not r["graph_replay_verified"] or r["full_graph_counts"].get("1", 0) < 2
            or r["request_sha256"] != digest(serve.serve_command(trial, max_model_len=length))):
        raise ValueError("Inconsistent prefill configuration")
    prompts = {}
    for row, (block, n) in zip(r["checks"], schedule(upper), strict=True):
        if (row["prompt_tokens"] != n or row["block"] != block or row["generated"] != GENERATE
                or row["phase"] != ("warmup" if block < 0 else "measured")
                or not 2 <= row["token_events"] <= GENERATE
                or not 0 < row["ttft_s"] < row["elapsed"] < math.inf
                or not 0 < row["tpot_s"] <= row["elapsed"] / (GENERATE - 1)
                or prompts.setdefault(n, row["prompt_sha256"]) != row["prompt_sha256"]):
            raise ValueError("Invalid schedule or timing")
    if len(set(prompts.values())) != 2:
        raise ValueError("Expected distinct prompts")
    return dict(diagnostic=True, count=6)


def compare(reports, upper=False):
    expected = UPPER if upper else BUDGETS
    by_budget = {}
    for report in reports:
        validate(report)
        key = report["chunk_budget"]
        if key not in expected or key in by_budget or (report["length"] == 16512) != upper:
            raise ValueError("Mixed or repeated scan settings")
        by_budget[key] = report
    base = by_budget.get(expected[0])
    if not base:
        raise ValueError("Missing scan control")
    results = []
    for budget, r in by_budget.items():
        if r["build_sha256"] != base["build_sha256"]:
            raise ValueError("Changed build")
        for n in (1024, 16384 if upper else 8192):
            def group(data):
                return [v for v in data["checks"] if v["prompt_tokens"] == n]

            rows = group(r)
            ref = group(base)
            if rows[0]["prompt_sha256"] != ref[0]["prompt_sha256"]:
                raise ValueError("Prompt changed between launches")
            hashes = {v["generated_sha256"] for v in rows + ref}
            timed = rows[1:]
            results.append(dict(chunk_budget=budget, prompt_tokens=n, token_match=len(hashes) == 1,
                                ttft_s=median(x["ttft_s"] for x in timed),
                                decode_tps=median(1 / x["tpot_s"] for x in timed),
                                elapsed=median(x["elapsed"] for x in timed)))
    return results


def run(out, budget, upper):
    from cdna2_inkling.ops import attention

    trial, length = profile(budget, upper)
    if not getattr(attention, "MINI_PARITY", False):
        raise ValueError("Expected the Mini parity candidate")
    out.mkdir()
    report = dict(diagnostic=True, checks=[], chunk_budget=budget, length=length, prefix_cache=False,
                  **bench.build_identity())
    with serve.serving(trial, out, max_model_len=length) as dispatch:
        cfg = serve.call("/server_info?config_format=json")["vllm_config"]
        scheduler = cfg["scheduler_config"]
        if (dispatch["method"] != "none" or len(dispatch["workers"]) != 1
                or dispatch["workers"][0]["kv"] != "bfloat16"
                or cfg["model_config"]["max_model_len"] != length
                or scheduler["max_num_batched_tokens"] != budget or scheduler["max_num_seqs"] != 1
                or cfg["parallel_config"]["world_size"] != 1 or cfg["cache_config"]["enable_prefix_caching"]):
            raise ValueError("Wrong scheduler, cache or model profile")
        report["request_sha256"] = digest(read(out / "server-command.json"))
        seed = bench.prompt(bench.PROMPTS[0])
        log = out / "logs/server.log"
        offset = log.stat().st_size
        for block, n in schedule(upper):
            row = measure(seed * (n // 1024), block)
            report["checks"].append(row)
            save(out / "receipt.json", report)
        counts = serve.graph_counts(log.read_bytes()[offset:].decode(errors="replace"))
        report.update(graph_replay_verified=counts.get("1", 0) >= 2, full_graph_counts=counts)
        save(out / "receipt.json", report)
        validate(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--max-num-batched-tokens", type=int, required=True, choices=serve.MINI_SCAN_BUDGETS)
    parser.add_argument("--upper", action="store_true", help="Separate 8K vs 16K follow-up with a 16K prompt")
    args = parser.parse_args()
    run(args.output, args.max_num_batched_tokens, args.upper)
