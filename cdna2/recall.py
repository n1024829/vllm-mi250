"""Diagnose the long-context Mini screen on the locked checkpoint, outside qualification."""
import argparse
from pathlib import Path

from . import serve
from .io import append, save
from .models import MINI, checkpoint_check, model_shape, models


def context_limit(original, capacity):
    """Measure recall at the engine limit without changing the original verdict."""
    if (original["case"] != "screening-6" or original["reasoning_effort"] != "low"
            or original["finish_reason"] != "length" or not original["prompt_tokens"]):
        raise ValueError("Expected the original truncated low-effort recall request")
    available = capacity - original["prompt_tokens"]
    if not original["max_tokens"] < available <= 4096:
        raise ValueError("Unexpected remaining context")
    row, = serve.application(only=6, max_tokens=available, effort="low")
    if row["prompt_tokens"] != original["prompt_tokens"] or row["expected"] != original["expected"]:
        raise ValueError("Recall prompt changed during context probe")
    return dict(row, diagnostic=True, context_limit=capacity)


def probe(output):
    def request(limit, effort):
        row, = serve.application(only=6, max_tokens=limit, effort=effort)
        if row["case"] != "screening-6" or not row["expected"].get("context_repetitions"):
            raise ValueError("The long-context screening fixture changed")
        append(output / "accuracy.jsonl", row)
        print({k: v for k, v in row.items() if k != "expected"}, flush=True)
        return row

    original = request(256, "low")
    result = {"verdict": "diagnostic", "original": original["verdict"]}
    if original["finish_reason"] == "length":
        extended = request(1024, "low")
        if extended["prompt_tokens"] != original["prompt_tokens"]:
            raise ValueError("Prompt length changed during completion-limit comparison")
        result["extended"] = extended["verdict"]
        result["more_than_256_required"] = (
            extended["verdict"] == "pass" and original["completion_tokens"] == 256
            and (extended["completion_tokens"] or 0) > 256)
    result["effort_none"] = request(256, "none")["verdict"]
    save(output / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    errors = checkpoint_check(args.checkpoint, hash_weights=True)
    if errors:
        parser.error(f"Checkpoint verification failed: {errors}")
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("Use a new output directory")
    trial = dict(runtime="plugin", tp=1, checkpoint=str(args.checkpoint),
                 shape=model_shape(models()[MINI]), revision=models()[MINI]["revision"])
    save(args.output / "config.json", trial)
    with serve.serving(trial, args.output):
        probe(args.output)


if __name__ == "__main__":
    main()
