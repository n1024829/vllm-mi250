"""M1.1 eager Mini teacher/decode attribution, one visible gfx90a die."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from vllm_cdna2 import runtime
from vllm_cdna2.io import read, rows, save
from vllm_cdna2.models.inkling2_mini import layer_probe, parity_check

# The stock target is already unsplit. Exercise the override on the default
# reader, where a singleton would normally launch several physical splits.
PROFILES = {"default": "default", "untuned": "untuned", "unsplit": "default"}
ARMS = tuple(PROFILES)
INPUTS = ("q", "key", "value", "relative_bias", "gate", "sinks")


def inspect_trace(result, layers, detail):
    """Summarise scalar evidence. Never infer a cache bug from lag differences."""
    failures = parity_check.scores(result)
    first = layer_probe.summarise(layers)
    return {
        "score_failures": failures,
        "ids": result["generated"]["token_ids"],
        "first": first,
        "gaps": [v["difference"] for v in result["checks"]],
        **detail_counts(detail),
    }


def detail_counts(detail):
    counts = {}
    for record in detail:
        key = (record["layer"], record["loop_pass"], record["stage"])
        values = record["rows"]
        if key in counts or [v["position"] for v in values] != list(range(2, 17)):
            raise ValueError("Duplicate or incomplete Mini detail")
        if any(type(v["differing"]) is not int or not 0 <= v["differing"] <= record["width"] for v in values):
            raise ValueError("Invalid difference count")
        counts[key] = [v["differing"] for v in values]

    def select(layer, stages, position):
        return {stage: counts[layer, 0, stage][position - 2] for stage in stages}

    return {
        "layer0": {str(p): select(0, (*INPUTS, "gated_output"), p) for p in (2, 5, 6)},
        "layer5_position5": select(5, ("conv_x",), 5),
        "layer5_position6": select(
            5, ("conv_x", "taps", "history_0", "history_1", "history_2", "history_3", "rounded"), 6
        ),
    }


def rounding(torch, tensors, position):
    """Vary only the numerator's probability rounding on captured layer 0 inputs."""
    index = position - 2
    length = 129 + index
    heads, dim = 24, 128

    def get(name, side="decode"):
        x = tensors[name][side][index]
        if not torch.isfinite(x).all():
            raise ValueError("Nonfinite Mini attention trace")
        return x.double()

    if any(not torch.equal(get(name), get(name, "teacher")) for name in INPUTS):
        return {"matched_inputs": False}

    def history(name):
        x = get(name).reshape(144, 8, dim)[:length]
        return x.transpose(0, 1).repeat_interleave(3, dim=0)

    q = get("q").reshape(heads, 1, dim)
    bias = get("relative_bias").reshape(heads, 144)[:, :length]
    scores = (q * history("key")).sum(-1) * dim**-0.5 + bias
    values = history("value")
    mass = scores.logsumexp(1)
    gate = get("gate").reshape(heads, dim).sigmoid()
    gate *= (mass - get("sinks").reshape(heads)).sigmoid()[:, None]

    def simulate(local, rounded):
        total = torch.zeros_like(gate)
        for start in range(0, length, 64):
            end = start + 64
            peak = scores[:, start if local else 0 : end].amax(1)
            p = (scores[:, start:end] - peak[:, None]).exp()
            if rounded:
                p = p.bfloat16().double()
            product = (p[:, :, None] * values[:, start:end]).sum(1)
            total += product * (peak - mass).exp()[:, None]
        return (total * gate).flatten()

    split, running = (simulate(local, True).bfloat16().double() for local in (True, False))
    decode, teacher = (get("gated_output", side).flatten() for side in ("decode", "teacher"))
    observed = decode != teacher
    predicted = split != running
    return dict(
        matched_inputs=True,
        observed=int(observed.sum()),
        predicted=int(predicted.sum()),
        overlap=int((observed & predicted).sum()),
        exact_endpoints=int((observed & (decode == split) & (teacher == running)).sum()),
        fp64_max=float((simulate(True, False) - simulate(False, False)).abs().max()),
    )


def replay_rounding(torch, path):
    tensors = {
        name: torch.load(path / f"0-0-{name}.pt", weights_only=True, map_location="cpu")
        for name in (*INPUTS, "gated_output")
    }
    return {str(p): rounding(torch, tensors, p) for p in (2, 5, 6)}


def check_launch(arm, capture):
    """Check the singleton launch separately from the logical reduction tiles."""
    partial = capture["partial"]
    splits = capture["decode_splits"]
    if partial.ndim != 4 or partial.shape[0] != 15 or type(splits) is not int:
        raise ValueError("Invalid Mini attention trace")
    tiles = partial.shape[1]
    if arm == "untuned":
        valid = splits == 0 and tiles == 1
    elif arm == "unsplit":
        valid = splits == 1 and tiles > 1
    else:
        valid = arm == "default" and splits > 1 and tiles > 1
    if not valid:
        raise ValueError(f"Unexpected {arm} Mini attention launch ({splits} splits, {tiles} tiles)")
    return dict(decode_splits=splits, tiles=tiles)


def analyse(path, arm, torch):
    config = read(path / "config.json")
    if (
        config["build_sha256"] != runtime.site_hash()
        or config["unsplit"] != (arm == "unsplit")
        or config["mini_projection"] != runtime.Profile(PROFILES[arm] == "default", None).projection
        or config["mini_fusion"] is not None
        or not config["layer_diagnostic"]
        or config["mode"] != "eager"
        or config["tp"] != 1
        or config["prefix_cache"]
    ):
        raise ValueError("Unexpected Mini trace configuration")
    result = inspect_trace(
        read(path / "result.json"), rows(path / "layers.jsonl"), rows(path / "detail.jsonl")
    )
    result["history"] = parity_check.convolution_history(torch, path)
    if arm == "untuned":
        result["rounding"] = replay_rounding(torch, path)
    for layer, name in ((0, "split.pt"), (5, "split5.pt")):
        capture = torch.load(path / name, weights_only=True, map_location="cpu")
        result[f"layer{layer}_launch"] = check_launch(arm, capture)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    from vllm_cdna2.models.inkling2_mini.components import gpu

    torch, devices = gpu()
    if len(devices) != 1 or os.getenv("VLLM_CDNA2_FUSION") is not None:
        parser.error("Expose one gfx90a die and unset fusion")
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    reports = {}
    for index, arm in enumerate((*ARMS, *reversed(ARMS))):
        path = out / f"{index}-{arm}"
        command = [
            sys.executable,
            "-m",
            layer_probe.__name__,
            "--mode",
            "eager",
            "--checkpoint",
            str(args.checkpoint),
            "--output",
            str(path),
        ]
        if arm == "unsplit":
            command.append("--unsplit")
        profile = PROFILES[arm]
        subprocess.run(command, env=dict(os.environ, VLLM_CDNA2_PROFILE=profile), check=True)
        report = analyse(path, arm, torch)
        reports[path.name] = report
        save(path / "attribution.json", report)
        if report["ids"] != reports["0-default"]["ids"] or (arm == "default" and report["score_failures"]):
            raise ValueError("Control failed or generated IDs changed")
    last = len(reports) - 1
    stable = all(reports[f"{i}-{arm}"] == reports[f"{last - i}-{arm}"] for i, arm in enumerate(ARMS))
    save(
        out / "drift.json",
        dict(diagnostic=True, devices=devices, build=runtime.site_hash(), stable=stable, arms=reports),
    )
    if not stable or any(r["score_failures"] for r in reports.values()):
        raise SystemExit("Inspect drift.json for launch-order or score differences")


if __name__ == "__main__":
    main()
