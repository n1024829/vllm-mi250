"""Bounded two-wheel MI250 qualification for the M2.25 layout comparison."""

import argparse
import json
import math
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from scripts.prepare_nano_layout import COMMITS, ROOT, checksum

ORDER = ("single-row", "single-fixed", "single-adaptive", "layout-row", "layout-fixed")
W1, W2, SINGLE = ("VLLM_CDNA2_NANO_" + k for k in ("PETIT_W1", "PETIT_W2", "SINGLE"))
METRICS = ("ttft", "elapsed", "prompt_tps", "decode_tps")


def read(path):
    return json.loads(path.read_bytes())


def check(ok, why):
    if not ok:
        raise ValueError(why)


def verify_bundle(bundle, expected):
    path = bundle / "bundle.json"
    check(checksum(path) == expected, "Wrong bundle")
    data = read(path)
    check(checksum(bundle / "mi210_nano_petit.py") == data["probe"], "Changed block harness")
    wheels = {}
    common = None
    for label, commit in COMMITS.items():
        kit = bundle / label
        info = data["kits"][label]
        check(info["commit"] == commit and checksum(kit / "manifest.json") == info["manifest"], "Changed kit")
        manifest = read(kit / "manifest.json")
        wheel = manifest["wheel"]
        check(
            Path(wheel).name == wheel
            and wheel.endswith(".whl")
            and manifest["files"][wheel] == info["wheel"],
            "Wrong wheel",
        )
        for name, value in manifest["files"].items():
            check(Path(name).name == name and checksum(kit / name) == value, "Changed kit file " + name)
        matches = manifest["historical_digests"]
        check(len(matches) == 4 and all(matches.values()), "Unverified archive")
        fixtures = {k: v for k, v in manifest["files"].items() if k != wheel}
        check(common is None or fixtures == common, "Unmatched fixtures")
        common = fixtures
        wheels[label] = kit / wheel
    return data, wheels


def environment(base, name):
    check(name in ORDER, "Unknown layout")
    env = {k: v for k, v in base.items() if not k.startswith("VLLM_CDNA2_")}
    if name.endswith(("-fixed", "-adaptive")):
        env.update({W1: "32", W2: "32"})
    if name.endswith("-adaptive"):
        env[SINGLE] = "32/8"
    return env


def stages():
    for label in COMMITS:
        yield label + "-row", "verify"
    for label in COMMITS:
        yield label + "-row", "blocks"
    yield "single-row", "eager-1"
    for name in ORDER:
        yield name, "combined-1"
    for name in ORDER:
        yield name, "http"
    # Each build rolls back in fresh engines, ending with all flags absent.
    for name in reversed(ORDER):
        yield name, "combined-2"


def distribution(values):
    check(len(values) == 2 and all(math.isfinite(x) and x > 0 for x in values), "Missing paired measurements")
    return dict(
        forward=values[0],
        reverse=values[1],
        median=statistics.median(values),
        minimum=min(values),
        maximum=max(values),
    )


def summarise(reports):
    result = {}
    for name in ORDER:
        pair = [reports[name, arm] for arm in ("combined-1", "combined-2")]
        result[name] = {
            phase: {key: distribution([r["boundary"][phase][key] for r in pair]) for key in METRICS}
            for phase in ("first", "warm")
        }
        result[name]["peak_bytes"] = distribution([r["peak_bytes"] for r in pair])
        result[name]["short"] = [r["cases"] for r in pair]
    return result


def schedule(root, launch, receipt):
    root.mkdir(parents=True)
    status = dict(
        status="running",
        bundle=receipt,
        completed=[],
        production_enabled=False,
        layouts={name: environment({}, name) for name in ORDER},
    )
    reports = {}
    identity = reference = routes = hardware = None

    def write():
        tmp = root / "status.tmp"
        tmp.write_text(json.dumps(status, indent=2, allow_nan=False) + "\n")
        tmp.replace(root / "status.json")

    try:
        for name, arm in stages():
            label = name.split("-")[0]
            folder = root / name
            stage = folder / arm
            stage.mkdir(parents=True)
            if not (folder / "verify").exists():
                shutil.copytree(root / (label + "-row") / "verify", folder / "verify")
            if arm == "combined-1" and name != "single-row":
                shutil.copytree(root / "single-row/eager-1", folder / "eager-1")
            status.update(current=[name, arm])
            write()
            launch(name, arm, stage)
            device = read(stage / "hardware.json")
            check(hardware is None or hardware == device, "Device changed")
            hardware = status["hardware"] = device
            if arm == "blocks":
                result = read(stage / "blocks.json")
                check(
                    result["parity"] == result["rollback"] == "passed" and len(result["timings"]) == 16,
                    "Block failure",
                )
            else:
                result = read(stage / "result.json")
                check(result["stage"] == "complete" and result["arm"] == arm, "Incomplete stage")
                if arm == "verify":
                    check(identity is None or identity == result["identity"], "Checkpoint changed")
                    identity = result["identity"]
                if arm.startswith("combined"):
                    proof = read(stage / "dispatch.json")
                    check(proof["routes"] and (routes is None or routes == proof["routes"]), "Route drift")
                    routes = proof["routes"]
                    for p in result["passes"]:
                        check(
                            p["digest"] and (reference is None or reference == p["digest"]),
                            "Cross-layout drift",
                        )
                        reference = p["digest"]
                    check(len(result["passes"]) == 2, "Missing pass")
                    reports[name, arm] = read(stage / "summary.json")
            status["completed"].append([name, arm])
            write()
        status.update(
            statistics=summarise(reports),
            routes=routes,
            decisions=reference,
            rollback="passed",
            http="passed",
            status="complete",
        )
    except BaseException as exc:
        status.update(status="stopped", failure=str(exc))
        raise
    finally:
        write()


def bounded(cmd, env, log, timeout):
    check(timeout > 0, "Deadline exhausted")
    with log.open("xb") as out:
        proc = subprocess.Popen(
            cmd, env=env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True, cwd=ROOT
        )
        try:
            code = proc.wait(timeout=timeout)
            check(code == 0, f"Worker exited {code}. Inspect {log.name}")
        finally:
            if proc.poll() is None or proc.returncode:
                for sig in (signal.SIGTERM, signal.SIGKILL):
                    try:
                        os.killpg(proc.pid, sig)
                    except ProcessLookupError:
                        break
                    if sig == signal.SIGTERM:
                        time.sleep(3)
                proc.wait(timeout=10)


def install(wheels, folder):
    for label, wheel in wheels.items():
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--quiet",
                "--no-deps",
                "--no-index",
                "--no-compile",
                "--target",
                folder / label,
                wheel,
            ],
            check=True,
            timeout=120,
        )
        shutil.copyfile(wheel.parent.parent / "mi210_nano_petit.py", folder / label / "mi210_nano_petit.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["check", "run"])
    parser.add_argument("model", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--approved-run")
    parser.add_argument("--stop-epoch", type=int)
    parser.add_argument("--commit")
    args = parser.parse_args()
    model, bundle = args.model.resolve(), args.bundle.resolve()
    data, wheels = verify_bundle(bundle, args.sha256)
    if args.mode == "run":
        check(
            sys.platform == "linux"
            and os.getenv("SLURM_JOB_ID")
            and args.approved_run
            and args.out
            and args.out.name == args.approved_run
            and re.fullmatch("[0-9a-f]{40}", args.commit or "")
            and args.stop_epoch
            and 0 < args.stop_epoch - time.time() <= 4 * 3600,
            "Missing allocation, run ID, revision or deadline",
        )
        check(os.getenv("TRITON_INTERPRET", "0") == "0", "GPU execution required")
        deadline = time.monotonic() + args.stop_epoch - time.time() - 300

        def interrupt(*_):
            raise InterruptedError("Job interrupted")

        signal.signal(signal.SIGTERM, interrupt)
    with tempfile.TemporaryDirectory() as folder:
        site = Path(folder)
        install(wheels, site)

        def base(label):
            return dict(
                os.environ,
                PYTHONPATH=str(site / label),
                PYTHONNOUSERSITE="1",
                PYTHONDONTWRITEBYTECODE="1",
                HF_HUB_OFFLINE="1",
                ATEN_CPU_CAPABILITY="avx2",
                VLLM_NO_USAGE_STATS="1",
            )

        if args.mode == "check":
            for label in COMMITS:
                env = environment(base(label), label + "-row")
                env.update(
                    VLLM_TARGET_DEVICE="cpu",
                    VLLM_CDNA2_ENABLE="0",
                    VLLM_CDNA2_NANO="1",
                    VLLM_ENABLE_V1_MULTIPROCESSING="0",
                    CUDA_VISIBLE_DEVICES="",
                    HIP_VISIBLE_DEVICES="",
                    ROCR_VISIBLE_DEVICES="",
                )
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "vllm_cdna2.models.mistral5_nano.run_4k",
                        "check",
                        model,
                        bundle / label,
                        data["kits"][label]["manifest"],
                    ],
                    check=True,
                    env=env,
                    timeout=1800,
                )
            return

        def launch(name, arm, stage):
            label = name.split("-")[0]
            env = environment(base(label), name)
            env.update(M225_WORKER="1", NANO_RUN_ID=name)
            cmd = [
                sys.executable,
                "-m",
                "scripts.nano_layout_worker",
                model,
                bundle / label,
                data["kits"][label]["manifest"],
                stage.parent,
                arm,
            ]
            if arm not in ("verify", "blocks"):
                cmd.extend(["--variant", "eager" if arm == "eager-1" else "combined", "--level", "qualify"])
            remaining = min(deadline - time.monotonic(), args.stop_epoch - time.time() - 300)
            limit = {"verify": 900, "blocks": 900, "http": 900}.get(arm, 1800)
            check(remaining >= (420 if arm == "http" else 780), "Insufficient time for next stage")
            bounded(cmd, env, stage / "stdout.log", min(remaining, limit))

        receipt = dict(
            **data,
            sha256=args.sha256,
            driver=args.commit,
            job=os.environ["SLURM_JOB_ID"],
            image=os.getenv("M225_IMAGE"),
        )
        schedule(args.out.resolve(), launch, receipt)


if __name__ == "__main__":
    main()
