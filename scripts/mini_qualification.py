"""M1.1 checks inside the pinned, isolated single-device Slurm worker."""

import argparse
import os
import statistics
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

from scripts.mi210_profiles import switches, workers
from scripts.mi210_queue import require
from vllm_cdna2 import runtime, telemetry
from vllm_cdna2.io import read, rows, save, sha
from vllm_cdna2.models.inkling2_mini import spec_bench

MODEL = Path("/model")
OUT = Path("/evidence")


def check_drift(report):
    arms = report["arms"]
    require(report["stable"] and len(arms) == 6, "Incomplete or unstable Mini traces")
    summary = {}
    for name, arm in arms.items():
        history = arm["history"]
        require(
            not arm["score_failures"]
            and not any(arm["first"].values())
            and not any(any(v) for v in history["cache_misses"].values())
            and not any(any(v["replay_misses"]) for v in history["positions"].values()),
            f"Mini score, layer or convolution drift in {name}",
        )
        summary[name] = dict(
            max_gap=max(arm["gaps"]), layer0=arm["layer0_launch"], layer5=arm["layer5_launch"]
        )
    return summary


def timing(path):
    values = [1 / row["tpot_s"] for row in rows(path / "requests.jsonl")]
    require(len(values) == 5 and min(values) > 0, "Missing Mini measurements")
    return dict(median=statistics.median(values), minimum=min(values), maximum=max(values))


def fusion_pair(root, index):
    """Measure both DSpark engines using the live server for prompt tokenization."""
    launch = read(root / "eager" / f"dspark-{index}" / "trial.json")
    runs = {}
    for arm in ("control", "A") if index == 0 else ("A", "control"):
        path = root / f"fusion-{index}-{arm}"
        flags = {} if arm == "control" else {"VLLM_CDNA2_FUSION": "A", "VLLM_CDNA2_DSPARK_FUSION": "A"}
        with patch.dict(os.environ, flags):
            trial = dict(launch, **runtime.build_identity())
            result = spec_bench.measure(trial, path, index, 5, False)
        worker = read(path / "worker-0.json")
        variant = flags.get("VLLM_CDNA2_FUSION")
        require(
            worker["mini_fusion"] == worker.get("dspark_fusion") == variant
            and worker["fusion_enabled"] is (variant is not None),
            "Wrong DSpark fusion dispatch",
        )
        runs[arm] = (path, result)
    left, a = runs["control"]
    right, b = runs["A"]
    require(a["recovery"] == b["recovery"], "DSpark fusion recovery changed")
    for key in ("steps", "proposed", "accepted", "verified", *(f"pos{i}" for i in range(7))):
        require(a["counters"][key] == b["counters"][key], f"DSpark fusion changed {key}")
    for file in ("warmups.jsonl", "requests.jsonl"):
        pair = spec_bench.compare(rows(left / file), rows(right / file))
        require(pair["greedy_parity"], "DSpark fusion stream mismatch")
    return {arm: timing(path) for arm, (path, _) in runs.items()}


def paired(root):
    result = {}
    for mode in ("eager", "decode-graph"):
        path = root / mode
        spec_bench.run(path, MODEL, None, 5, mode, method="dspark", mtp=Path("/mtp"), proof_v2=True)
        result[mode] = {f"{m}-{i}": timing(path / f"{m}-{i}") for i in range(2) for m in ("none", "dspark")}
    for index in range(2):
        result[f"fusion-{index}"] = fusion_pair(root, index)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=("switches", "target", "full"))
    parser.add_argument("commit")
    parser.add_argument("sif_sha256")
    parser.add_argument("job")
    parser.add_argument("wheel", type=Path)
    args = parser.parse_args()
    from vllm_cdna2.kernels.common import attention
    from vllm_cdna2.models.inkling2_mini.components import gpu

    runtime.check_version()
    torch, devices = gpu()
    require(len(devices) == 1, "Expected one allocated gfx90a device")
    require(not runtime.profile().fusion and not os.getenv("VLLM_CDNA2_DSPARK_FUSION"), "Unset fusion")
    if args.scope == "full":
        require(len(telemetry.snapshot()["hbm_devices"]) == 1, "Need one physical GPU for DSpark telemetry")
        require(os.getenv("ROCR_VISIBLE_DEVICES") == "0", "DSpark receipts require a single GPU at index 0")
    report = dict(
        scope=args.scope,
        commit=args.commit,
        job=args.job,
        wheel_sha256=sha(args.wheel),
        sif_sha256=args.sif_sha256,
        device=torch.cuda.get_device_name(0),
        site=runtime.site_hash(),
    )
    with patch.dict(os.environ):
        switches(torch, attention, runtime)
    report["switches"] = "passed"
    if args.scope != "switches":
        subprocess.run(
            [
                sys.executable,
                "-m",
                "vllm_cdna2.models.inkling2_mini.drift",
                "--checkpoint",
                str(MODEL),
                "--output",
                str(OUT / "drift"),
            ],
            check=True,
        )
        report["drift"] = check_drift(read(OUT / "drift/drift.json"))
        workers(MODEL, OUT / "isolation")
        isolation = read(OUT / "isolation/result.json")
        require(isolation["stage"] == "complete" and not isolation["failures"], "Mini isolation failed")
        report["isolation"] = "passed"
    if args.scope == "full":
        report["decode_tokens_per_second"] = paired(OUT)
    require(runtime.profile().tuned and not runtime.profile().fusion, "Default profile was not restored")
    save(OUT / "summary.json", report)
    print("M1.1 checks passed", report, flush=True)


if __name__ == "__main__":
    main()
