"""Matched reuse and rotation study for the Mini parity site. No dispatch changes."""

import argparse
import math
from pathlib import Path
from statistics import median

from vllm_cdna2.io import append, save, sha
from vllm_cdna2.models.inkling2_mini import linear_timing as linear
from vllm_cdna2.models.inkling2_mini.components import gpu
from vllm_cdna2.runtime import build_identity, check_version

MIB = 2**20
WIDTHS = (8, 16, 5, 10, 1)


def compare(reuse, rotated, budget):
    for key in ("streams", "n", "k", "tokens", "dtype", "control", "graph_launches", "slots"):
        if reuse[key] != rotated[key]:
            raise ValueError(f"Unmatched projection {key}")
    s, n, k = (reuse[key] for key in ("streams", "n", "k"))
    count, size, launches = linear.rotation(s, n, k, budget)
    if (
        reuse["rotation"] is not False
        or rotated["rotation"] is not True
        or reuse["weight_bytes"] * count != size
        or rotated["weight_bytes"] != size
        or reuse["slots"] != count
        or reuse["graph_launches"] != launches
    ):
        raise ValueError("Incorrect weight working set")
    baseline = reuse["control"]
    names = ["-".join(map(str, p)) for p in linear.launches(s, n)]
    usable = set(names)
    for arm in (reuse, rotated):
        samples = arm["samples_us"]
        if (
            baseline != names[0]
            or baseline not in samples
            or samples.keys() & arm["rejected"].keys()
            or samples.keys() | arm["rejected"].keys() != set(names)
            or any(len(seq) != 15 or not all(0 < v < math.inf for v in seq) for seq in samples.values())
            or arm["median_us"] != {key: median(seq) for key, seq in samples.items()}
        ):
            raise ValueError("Invalid projection timings")
        usable.intersection_update(samples)

    def best(arm):
        return min((key for key in names if key in usable), key=arm["median_us"].get)

    hot, cold = best(reuse), best(rotated)

    def ratio(arm, key):
        return arm["median_us"][key] / arm["median_us"][baseline]

    return dict(
        reuse_best=hot,
        rotation_best=cold,
        changed=hot != cold,
        reuse_choice_rotated_ratio=ratio(rotated, hot),
        rotated_ratio=ratio(rotated, cold),
        rotated_choice_reuse_ratio=ratio(reuse, cold),
    )


def run(torch, output, tokens, budget):
    for i, (s, n, k, fp) in enumerate(linear.shapes()):
        arms = {}
        for rotate in (False, True) if i % 2 == 0 else (True, False):
            torch.manual_seed(20261215 + i)
            arms[rotate] = linear.measure(
                torch,
                s,
                n,
                k,
                torch.float32 if fp else torch.bfloat16,
                tokens,
                ring_bytes=budget,
                rotate=rotate,
            )
        append(
            output / "components.jsonl",
            dict(reuse=arms[False], rotated=arms[True], comparison=compare(arms[False], arms[True], budget)),
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--tokens", type=int, required=True, choices=WIDTHS)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Choose an empty output folder")
    torch, devices = gpu()
    if len(devices) != 1 or "MI210" not in torch.cuda.get_device_name(0):
        raise ValueError("Expose one MI210")
    props = torch.cuda.get_device_properties(0)
    l2 = int(getattr(props, "L2_cache_size", 0) or getattr(props, "l2_cache_size", 0) or 0)
    budget = max(64 * MIB, 4 * l2)
    if budget > 256 * MIB:
        raise ValueError("Unexpected L2 size")
    save(
        out / "config.json",
        dict(
            tokens=args.tokens,
            devices=devices,
            vllm=check_version(),
            l2_reported_bytes=l2 or None,
            budget=budget,
            **build_identity(),
        ),
    )
    run(torch, out, args.tokens, budget)
    save(
        out / "complete.json",
        dict(
            cases=len(list(linear.shapes())),
            config=sha(out / "config.json"),
            measurements=sha(out / "components.jsonl"),
        ),
    )


if __name__ == "__main__":
    main()
