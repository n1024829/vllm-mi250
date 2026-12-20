"""Diagnose the long-context Mini screen on the locked checkpoint, outside qualification."""

import argparse
from pathlib import Path

from vllm_cdna2 import serve
from vllm_cdna2.catalog import MINI, checkpoint_check, model_shape, models
from vllm_cdna2.io import append, digest, read, save

ORIGINAL = "62846d85c9df65b2d0da8f2bc616f6c36449c5b13a8986c379e837252a8cfbcf"


def check_suite(rows):
    """Re-evaluate raw answers. No budget or renderer control can fill a missing case."""
    import json
    import re

    fixtures = read(serve.DATA / "prompts.json")
    expected = {
        f"{group}-{i}": c for group in ("screening", "confirmation") for i, c in enumerate(fixtures[group])
    }
    if len(rows) != 11 or {r["case"] for r in rows} != set(expected):
        raise ValueError("Need exactly the original eleven cases")
    for row in rows:
        case = expected[row["case"]]
        text = row["observed"].strip()
        if (
            row.get("diagnostic")
            or row.get("chunk_budget", 512) != 512
            or row["verdict"] != "pass"
            or row["expected"] != case
            or row["finish_reason"] != "stop"
            or row["max_tokens"] != 256
            or row["tool_calls"]
            or row["reasoning_effort"] != "low"
            or row["stop_policy"] != "model-eos"
            or not text
            or re.search(r"</?think>|<\|(?:analysis|reasoning)\|>", text, re.I)
        ):
            raise ValueError("Changed or incomplete application result")
        if row["case"] == "screening-6":
            messages = [
                {
                    "role": "user",
                    "content": case["prompt"].replace(
                        "{context}", "blue pebble " * case["context_repetitions"]
                    ),
                }
            ]
            request = dict(
                model=serve.MODEL,
                messages=messages,
                temperature=0,
                seed=7,
                reasoning_effort="low",
                max_tokens=256,
                return_token_ids=True,
            )
            if (
                row["prompt_tokens"] != 1710
                or row["prompt_sha256"] != ORIGINAL
                or row["request_sha256"] != digest(request)
                or not 0 < row["completion_tokens"] <= 256
                or not 0 <= row["reasoning_tokens"] < row["completion_tokens"]
            ):
                raise ValueError("Original recall request or accounting changed")
        if not (
            json.loads(text) == case["json"]
            if "json" in case
            else text == case["exact"]
            if "exact" in case
            else re.search(r"(?<!\w)" + re.escape(case["contains"]) + r"(?!\w)", text)
        ):
            raise ValueError("Wrong answer")
    return True


def context_limit(original, capacity):
    """Measure recall at the engine limit without changing the original verdict."""
    if (
        original["case"] != "screening-6"
        or original["reasoning_effort"] != "low"
        or original["finish_reason"] != "length"
        or not original["prompt_tokens"]
    ):
        raise ValueError("Expected the original truncated low-effort recall request")
    available = capacity - original["prompt_tokens"]
    if not original["max_tokens"] < available <= 4096:
        raise ValueError("Unexpected remaining context")
    (row,) = serve.application(only=6, max_tokens=available, effort="low")
    if (
        row["prompt_tokens"] != original["prompt_tokens"]
        or row["expected"] != original["expected"]
        or (row.get("prompt_sha256") != original.get("prompt_sha256"))
    ):
        raise ValueError("Recall prompt changed during context probe")
    return dict(row, diagnostic=True, context_limit=capacity)


def probe(output):
    def request(limit, effort):
        (row,) = serve.application(only=6, max_tokens=limit, effort=effort)
        if row["case"] != "screening-6" or not row["expected"].get("context_repetitions"):
            raise ValueError("The long-context screening fixture changed")
        append(output / "accuracy.jsonl", row)
        print({k: v for k, v in row.items() if k != "expected"}, flush=True)
        return row

    original = request(256, "low")
    result = {"verdict": "diagnostic", "original": original["verdict"]}
    if original["finish_reason"] == "length":
        extended = request(1024, "low")
        if extended["prompt_tokens"] != original["prompt_tokens"] or extended.get(
            "prompt_sha256"
        ) != original.get("prompt_sha256"):
            raise ValueError("Prompt length changed during completion-limit comparison")
        result["extended"] = extended["verdict"]
        result["more_than_256_required"] = (
            extended["verdict"] == "pass"
            and original["completion_tokens"] == 256
            and (extended["completion_tokens"] or 0) > 256
        )
    result["effort_none"] = request(256, "none")["verdict"]
    save(output / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("eager", "decode-graph"), default="eager")
    parser.add_argument("--chunk-budget", type=int, choices=(256, 512, 1024), default=512)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    errors = checkpoint_check(args.checkpoint, hash_weights=True)
    if errors:
        parser.error(f"Checkpoint verification failed: {errors}")
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("Use a new output directory")
    trial = dict(
        runtime="plugin",
        tp=1,
        prefix_cache=False,
        mode=args.mode,
        chunk_budget=args.chunk_budget,
        checkpoint=str(args.checkpoint),
        shape=model_shape(models()[MINI]),
        revision=models()[MINI]["revision"],
    )
    save(args.output / "config.json", trial)
    with serve.serving(trial, args.output):
        probe(args.output)
        suite = [
            dict(row, diagnostic=args.chunk_budget != 512, chunk_budget=args.chunk_budget)
            for group in ("screening", "confirmation")
            for row in serve.application(group)
        ]
        save(args.output / "suite.json", suite)
        if args.chunk_budget == 512:
            check_suite(suite)
            print("Original application suite passed")


if __name__ == "__main__":
    main()
