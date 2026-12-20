"""Admission-independent MI210 loader plan and evidence checks. Standard library only."""
import argparse
from hashlib import sha256
from math import isfinite
from pathlib import Path
import re
from statistics import median

from cdna2 import fusion
from cdna2.io import read, save, sha
from cdna2.models import MINI, ROOT, models
from cdna2.runtime import runtime
from scripts import expert_candidates as candidate, mini_loader

# Exact labelled sources compiled and interpreted on CPU, including _decode.
PINS = {
    "control": "0c4677ea83a0324142ddcac9715662a81733bab33c19b3420cfb64d6c3d95cbe",
    "packed16": "7cf5aeb0823039f79979b7a3bf3267c5547cce2ec946a50f8c9528a181703810",
    "normal": "4b70b14b53f1c812f7976aa5bfaa0c6c73269a8e49e70eaecf366b28dc32cef1",
    "trunc_signed": "98542871cb6a6a7221c74913fb95822d72079bdbe0bbe8e9c22cc6d4b32d6994",
}
LAYERS = {"nvfp4": (0, 1, 2, 3), "mxfp8": (20, 21, 22, 23)}
FILES = ("expert_candidates.py", "expert_device.py", "expert_trial.py", "expert-loaders.sh", "expert-operands.json",
         "mini_loader.py", "mini_loader_device.py", "fusion_compile.py", "runtime.sh", "mini-mi210-linear.json")
SEED = 8411


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sources(site):
    base = (site / mini_loader.OPS).read_bytes().decode()
    result = {}
    for mode, pin in PINS.items():
        fmt = "mxfp8" if mode == "trunc_signed" else "nvfp4"
        text = candidate.labelled(candidate.generate(base, fmt, mode), mode)
        require(sha256(text.encode()).hexdigest() == pin, "Unreviewed generated loader " + mode)
        result[mode] = text
    return result


def modes(fmt, rows):
    baseline = ["control", "packed16"] if fmt == "nvfp4" and rows != 8 else ["control"]
    return [*baseline, candidate.PICKS[fmt]]


def params(fmt, repeat, rows, mode):
    require(mode in modes(fmt, rows), "Wrong loader arm")
    return mini_loader.parameters("packed16" if mode == "packed16" else "control", repeat, fmt == "nvfp4", rows)


def matrix():
    for fmt, layers in LAYERS.items():
        for repeat in (8, 1):
            for rows in (8, 64, 128):
                for pattern in (("repeated",) if rows == 8 else ("repeated", "skewed", "dispersed")):
                    yield dict(format=fmt, layers=list(layers), repeat=repeat, rows=rows, pattern=pattern,
                               arms=modes(fmt, rows))


def plan(site):
    identity = fusion.verify(site, "control", site)
    sources(site)
    model = models()[MINI]
    shard, = [f for f in model["files"] if f["name"].startswith("model-") and f["name"].endswith(".safetensors")]
    oracle = read(ROOT / "scripts/expert-operands.json")
    keys = {f"{layer}/{repeat}" for layers in LAYERS.values() for layer in layers for repeat in (8, 1)}
    require(oracle["checkpoint_sha256"] == shard["sha256"] and set(oracle["decoded_sha256"]) == keys
            and all(re.fullmatch("[a-f0-9]{64}", h) for h in oracle["decoded_sha256"].values()),
            "Mismatched CPU operand manifest")
    return dict(component_only=True, qualifies=False, execution_authorized=False, device_execution=False,
                site=identity, source=mini_loader.PIN, generated=PINS.copy(), revision=model["revision"],
                decoded_sha256=oracle["decoded_sha256"],
                checkpoint=shard["name"], checkpoint_sha256=shard["sha256"], image=runtime()["stock_image"],
                scripts={name: sha(ROOT / "scripts" / name) for name in FILES},
                seed=SEED, cases=list(matrix()), steps=["original", "changed", "restored"],
                timing=dict(banks=["fixed", "rotating"], blocks=20, launches=10, warmup=4))


def statistics(baseline, trial):
    for series in (baseline, trial):
        require(len(series) == 20 and all(type(t) in (float, int) and isfinite(t) and t > 0 for t in series),
                "Broken timing series")
    ratios = [a / b for a, b in zip(baseline, trial, strict=True)]
    center = median(ratios)
    return dict(baseline_ms=baseline, trial_ms=trial, paired_ratio=center,
                paired_mad=median(abs(r - center) for r in ratios),
                by_order=[median(ratios[::2]), median(ratios[1::2])])


def pairs(case):
    for mode in case["arms"][:-1]:
        for banks in ("fixed", "rotating"):
            yield f"{mode}/{banks}"


def binary(item, mode, grouped):
    name = "_grouped_mm_" + mode if grouped else "_decode"
    require(item["name"] == name and item["mode"] == mode and item["denorm"] == 3 and
            all(re.fullmatch("[0-9a-f]{64}", item[key]) for key in ("binary_sha256", "assembly_sha256")),
            "Unverified binary")


def check_case(case, data, capture):
    require(data["case"] == case and len(data["layers"]) == 4, "Wrong case or bank count")
    fmt, repeat, rows = case["format"], case["repeat"], case["rows"]
    for layer, record in zip(case["layers"], data["layers"], strict=True):
        require(record["layer"] == layer and len(record["steps"]) == 3, "Missing route check")
        original = record["steps"][0]["reference"]
        for i, step in enumerate(record["steps"]):
            ref = step["reference"]
            require(re.fullmatch("[a-f0-9]{64}", ref) and (original == ref) == (i != 1)
                    and set(step["arms"]) == set(case["arms"]), "Bad route change or restore")
            texts = set()
            for mode, entry in step["arms"].items():
                binary(entry, mode, True)
                cfg, opts = params(fmt, repeat, rows, mode)
                require(entry["output"] == ref and entry["words"] == rows * 2304 and
                        entry["grid"] == [rows, 72] and entry["constants"] == cfg and entry["options"] == opts and
                        re.fullmatch("[a-f0-9]{64}", entry["text_sha256"]), "Invalid projection evidence")
                texts.add(entry["text_sha256"])
            require(len(texts) == len(case["arms"]), "Reused machine code")
    timing = data["timing"]
    require(set(timing) == (set() if capture else set(pairs(case))), "Missing or unexpected timings")
    for entry in timing.values():
        require(entry == statistics(entry["baseline_ms"], entry["trial_ms"]), "Changed timing summary")


def verify(expected, data, capture=False):
    require(data["plan"] == expected and data["device_execution"] is True and data["capture"] is capture
            and data["qualifies"] is False and data["triton"] == "3.9.0"
            and data["vllm"].split("+")[0] == runtime()["vllm"], "Wrong trial or runtime")
    card, = data["devices"]
    require(card["arch"] == "gfx90a" and "MI210" in card["name"] and "synthetic" not in card["name"].lower()
            and card["supported"] is True, "Wrong device")
    probes = data["probes"]
    banks = data["banks"]
    require(len(probes) == 8 and len(banks) == 16, "Incomplete operand evidence")
    for fmt, layers in LAYERS.items():
        counts = ({"direct": 30464, "scale": 35072} if fmt == "nvfp4" else
                  {"direct": 60198, "scale": 4864, "nan": 474})
        for kind, count in counts.items():
            for mode in (modes(fmt, 64) if kind == "direct" else ["control"]):
                key = f"{fmt}/{kind}"
                entry = probes[f"{key}/{mode}"]
                binary(entry, mode, False)
                require(entry["pairs"] == count and re.fullmatch("[0-9a-f]{64}", entry["output"]) and
                        entry["output"] == probes[f"{key}/control"]["output"], "Wrong operand probe")
        for repeat in (8, 1):
            for layer in layers:
                entry = banks[f"{layer}/{repeat}"]
                require(entry["words"] == 128 * 2304 * (2304 if repeat == 8 else 1152)
                        and entry["sha256"] == expected["decoded_sha256"][f"{layer}/{repeat}"]
                        and entry["arms"] == modes(fmt, 64) and entry["eligible"] is True,
                        "Missing real operand coverage")
    for case, result in zip(expected["cases"], data["results"], strict=True):
        check_case(case, result, capture)
    return sum(len(row["timing"]) for row in data["results"])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("plan", "verify"))
    cli.add_argument("site", type=Path)
    cli.add_argument("path", type=Path)
    cli.add_argument("--capture", action="store_true")
    args = cli.parse_args()
    expected = plan(args.site)
    if args.action == "plan":
        if args.path.exists() or args.capture:
            cli.error("Use a new plan path without --capture")
        save(args.path, expected)
        print(len(expected["cases"]), "cases, CPU plan only", sha(args.path))
    else:
        print(verify(expected, read(args.path), args.capture), "verified pairs, component only")


if __name__ == "__main__":
    main()
