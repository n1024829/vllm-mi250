"""Single trial entry point. Writes evidence before returning."""
import argparse
import os
import sys
import time
from pathlib import Path

from .io import read, save, save_rows


def fake(trial, output):
    case = trial["candidate"]
    time.sleep(0.04)
    if case == "stall":
        for _ in range(300):
            if (output / "cancel").exists():
                return {"verdict": "crash", "error": "interrupted by supervisor"}
            time.sleep(.1)
    if case == "oom":
        return {"verdict": "oom", "error": "simulated OOM"}
    if case == "crash":
        os._exit(9)
    if case == "transient" and output.name == "1":
        return {"verdict": "transient", "error": "simulated temporary I/O failure"}
    if case in {"unavailable", "missing"}:
        return {"verdict": "unsupported" if case == "unavailable" else "blocked",
                "error": "simulated unavailable capability or checkpoint"}
    bad = case in {"contamination", "drift"}
    collection = []
    for block in range(12):
        speed = {"baseline": 10, "contamination": 50, "drift": 30, "unstable": 9 + block % 4,
                 "faster": 12, "tp2": 11}.get(case, 10)
        collection.append({"status": "pass", "block": block, "concurrency": 1,
                           "prompt_id": "fixed", "start": block * 20,
                           "end": block * 20 + 0.2 + 127 / speed, "input_tokens": 1024,
                           "output_tokens": 128, "ttft_s": 0.2, "tpot_s": 1 / speed})
    for row in collection:
        row.update(trial=trial["id"], attempt=int(output.name), engine=row["block"] // 6)
    save_rows(output / "requests.jsonl", collection)
    save_rows(output / "accuracy.jsonl", [{"stage": "isolation" if case == "contamination" else "logprobs",
                                           "case": "mock", "verdict": "failed" if bad else "pass"}])
    save(output / "dispatch.json", {"mode": "simulation", "peak_bytes": 1024})
    return {"verdict": "failed" if bad else "pass", "fresh_starts": 2, "independent_reference": True,
            "isolation_failed": case == "contamination"}


def execute(trial, output):
    kind = trial["kind"]
    if kind == "fake":
        return fake(trial, output)
    if trial["runtime"] != "legacy":
        from .runtime import check_version
        check_version()
    from . import components
    torch, devices = components.gpu()
    expected = len(trial["gpu_ids"])
    if len(devices) != expected:
        raise RuntimeError(f"Expected {expected} selected GPUs, observed {len(devices)}")
    if kind == "device":
        return components.test_device(torch, devices, trial, output)
    if kind == "collective":
        return components.collective(torch, output)
    if kind == "plugin":
        from .plugin import probe
        save(output / "dispatch.json", probe())
        return components.plugin_smoke(torch, output)
    if kind == "in_process":
        from .isolation import offline_diagnostic
        return offline_diagnostic(trial, output)
    if kind in {"mini", "profile"}:
        from .serve import mini
        return mini(dict(trial, attempt=trial.get("attempt", output.name)), output, kind == "profile")
    from .expert_gpu import screen
    fn = {"prefix": components.official_components, "components": components.components,
          "projection": components.projection, "experts": screen}[kind]
    torch.cuda.reset_peak_memory_stats()
    result = fn(torch, trial, output)
    result["peak_bytes"] = torch.cuda.max_memory_allocated()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trial", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        trial = read(args.trial)
        if trial["kind"] == "fake":
            from .campaign import lock
            with lock(args.output / "worker.lock"):
                if (args.output / "cancel").exists():
                    return
                result = execute(trial, args.output)
        else:
            result = execute(trial, args.output)
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        is_oom = "out of memory" in str(error).lower()
        result = {"verdict": "oom" if is_oom else "failed", "error": str(error)}
    save(args.output / "result.json", result)


if __name__ == "__main__":
    main()
