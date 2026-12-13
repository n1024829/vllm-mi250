"""Start a fresh Mini target and generate one greedy ID per CPU forward, without any draft."""

import argparse
from pathlib import Path

import torch
from safetensors import safe_open
from tokenizers import Tokenizer

from cdna2 import hf_reference
from cdna2.dflash_cpu import CPUProjection
from cdna2.dspark_cpu import PROMPTS, features
from cdna2.io import read, save, sha
from cdna2.models import MINI, checkpoint_check, models


@torch.inference_mode()
def replay(checkpoint, comparison, output, case, manifest=None, upstream=None):
    if output.exists():
        raise ValueError("Use a fresh output directory")
    if errors := checkpoint_check(checkpoint, hash_weights=True):
        raise ValueError(f"Mini verification failed: {errors}")
    hf_reference.check_rounding(torch, "cpu")
    tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    from scripts.dspark_workloads import inputs

    cases = inputs(tokenizer, PROMPTS, checkpoint, manifest, upstream, case)
    (shard,) = [p["name"] for p in models()[MINI]["files"] if p["name"].startswith("model-")]
    with safe_open(str(checkpoint / shard), framework="pt", device="cpu") as weights:
        model, _, source = hf_reference.load(torch, checkpoint, weights, "cpu", cpu_projection=CPUProjection())
    output.mkdir(parents=True)
    failed = []
    records = {key: read(comparison / f"{key}.json") for key in cases}

    def priority(key):
        result = records[key].get("decode", {})
        return result.get("parity", True) and all(s["comparison"]["match"] for s in result.get("steps", []))

    for name in sorted(cases, key=priority):
        path = comparison / f"{name}.json"
        record = records[name]
        if any(record[k] != value for k, value in cases[name].items()):
            raise ValueError("Changed workload")
        if record.get("status") in ("too_long", "error"):
            save(output / path.name, dict(status=record["status"], comparison_sha256=sha(path)))
            if record["status"] == "error":
                failed.append(name)
            continue
        ids = cases[name]["input_ids"]
        committed = record["decode"]["generated"]
        if (
            not committed
            or len(ids) + len(committed) > 128
            or ids != record["input_ids"]
            or source != record["target_source"]
            or record["draft"]["target_revision"] != models()[MINI]["revision"]
        ):
            raise ValueError(f"Invalid CPU comparison for {name}")
        greedy, first = [], None
        for i, observed in enumerate(committed):
            _, scores = features(model, ids + greedy)
            expected = scores[-1]
            greedy.append(expected)
            if first is None and expected != observed:
                first = dict(position=i, expected=expected, observed=observed)
                failed.append(name)
            print(name, i, expected, observed, flush=True)
        save(
            output / f"{name}.json",
            dict(
                input_ids=ids,
                greedy=greedy,
                committed=committed,
                first_divergence=first,
                parity=first is None,
                comparison_sha256=sha(path),
                diagnostic=True,
                replay=(
                    f'python scripts/dspark-greedy.py --checkpoint "{checkpoint}" '
                    f'--comparison "{comparison}" --case {name} --output "{output}-{name}-replay"'
                    + (f' --manifest "{manifest}"' if manifest else "")
                    + (f' --upstream "{upstream}"' if upstream else "")
                ),
            ),
        )
    if failed:
        raise ValueError(f"Independent CPU greedy mismatch in {failed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "comparison", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--case")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--upstream", type=Path)
    torch.set_num_threads(4)
    replay(**vars(parser.parse_args()))
