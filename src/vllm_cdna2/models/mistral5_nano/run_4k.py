"""Prepare, verify or run one Nano 4K qualification. No provider or network operations."""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from zipfile import ZipFile

import vllm_cdna2
from vllm_cdna2 import runtime
from vllm_cdna2.io import read, save, sha
from vllm_cdna2.models.mistral5_nano import qualification as q
from vllm_cdna2.models.mistral5_nano.nano_full import require

MODULE = "vllm_cdna2.models.mistral5_nano.run_4k"
ENV = dict(
    VLLM_CDNA2_ENABLE="1",
    VLLM_CDNA2_PROFILE="default",
    VLLM_CDNA2_NANO="1",
    VLLM_CDNA2_NANO_4K="1",
    VLLM_CDNA2_NANO_INDEX="scalar",
    VLLM_PLUGINS="vllm_cdna2",
    VLLM_ENABLE_V1_MULTIPROCESSING="0",
    VLLM_ROCM_USE_AITER="0",
    VLLM_NO_USAGE_STATS="1",
    VLLM_USE_RUST_FRONTEND="0",
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    ATEN_CPU_CAPABILITY="avx2",
    ROCR_VISIBLE_DEVICES="0",
)


def verify_wheel(wheel):
    package = Path(vllm_cdna2.__file__).resolve().parent
    with ZipFile(wheel) as z:
        members = {p for p in z.namelist() if p.startswith("vllm_cdna2/")}
        require(f"{MODULE.replace('.', '/')}.py" in members, "Wrong wheel")
        for p in members:
            require((package.parent / p).read_bytes() == z.read(p), f"Installed wheel differs at {p}")


def prepare(args):
    verify_wheel(args.wheel)
    args.kit.mkdir(parents=True)
    for file, name in [
        (args.plan, "nano-plan.json"),
        (args.original, "original.json"),
        (args.reference, "reference.json"),
        (args.wheel, args.wheel.name),
        (args.launcher, "nano-4k.sh"),
        (args.profile, "nano-4k.yaml"),
    ]:
        shutil.copyfile(file, args.kit / name)
    _, expected, _ = q.inputs(args.kit, args.model, verify=True)
    manifest = dict(
        files={p.name: sha(p) for p in sorted(args.kit.iterdir())},
        runtime=runtime.runtime()["stock_image"],
        wheel=args.wheel.name,
        historical_digests=q.archive_comparison(read(args.archive), expected),
    )
    save(args.kit / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2))
    print("Manifest SHA256", sha(args.kit / "manifest.json"))


def verify(kit, checksum):
    path = kit / "manifest.json"
    require(sha(path) == checksum, "Wrong manifest checksum")
    manifest = read(path)
    wheel = manifest["wheel"]
    require(
        Path(wheel).name == wheel
        and wheel.endswith(".whl")
        and manifest["runtime"] == runtime.runtime()["stock_image"]
        and set(manifest["files"])
        == {"nano-plan.json", "original.json", "reference.json", wheel, "nano-4k.sh", "nano-4k.yaml"},
        "Unexpected kit",
    )
    for name, value in manifest["files"].items():
        require(sha(kit / name) == value, "Changed kit file: " + name)
    verify_wheel(kit / wheel)


def schedule(launch, root, deadline, clock=time.monotonic, *, http=False):
    outputs = {}
    status = dict(status="running", order=[], production_enabled=False, seconds={})
    try:
        for name in ("verify", *q.ARMS):
            remaining = deadline - clock()
            require(
                remaining > 0 and (name == "verify" or remaining >= 480),
                "Insufficient time for a fresh launch",
            )
            status.update(stage=name, remaining_seconds=int(remaining))
            save(root / "status.json", status)
            result = launch(name, remaining)
            completed = clock()
            status["seconds"][name] = completed - (deadline - remaining)
            require(completed <= deadline and result["stage"] == "complete", "Incomplete or late stage")
            if name != "verify":
                require(
                    result["arm"] == name
                    and len(result["passes"]) == 2
                    and result["passes"][0]["digest"] == result["passes"][1]["digest"],
                    "Missing repeatable passes",
                )
                if name.startswith("mtp"):
                    require(result["rollback"]["accepted"] > 0, "Missing native rollback")
                outputs[name] = result
            status["order"].append(name)
        status.update(q.paired(outputs))
        if http:
            remaining = deadline - clock()
            status.update(stage="http", remaining_seconds=int(remaining), http="insufficient time")
            if remaining >= 720:
                status.update(http="starting")
                save(root / "status.json", status)
                result = launch("http", remaining)
                completed = clock()
                status["seconds"]["http"] = completed - (deadline - remaining)
                require(result["stage"] == "complete" and completed <= deadline, "Incomplete loopback smoke")
                status["order"].append("http")
                status.update(http="passed")
        status.update(status="incomplete" if http and status["http"] != "passed" else "complete")
    except BaseException as exc:
        status.update(status="stopped", failure=str(exc))
        raise
    finally:
        save(root / "status.json", status)
    return status


def supervise(args):
    start = time.monotonic()
    require(
        sys.platform == "linux" and args.approved_run and args.approved_run == args.out.name,
        "Explicit per-run approval ID must match the new evidence directory",
    )
    # Also respect the remaining wall clock of the rental, including host startup.
    budget = min(q.WORK_SECONDS, args.stop_epoch - time.time() - 300)
    require(budget >= 480, "No startup allowance before shutdown reserve")
    args.out.mkdir(parents=True)

    def interrupt(*_):
        raise InterruptedError("Controller interrupted")

    signal.signal(signal.SIGTERM, interrupt)

    def launch(name, remaining):
        stage = args.out / name
        stage.mkdir()
        cmd = [
            sys.executable,
            "-m",
            MODULE,
            "worker",
            str(args.model),
            str(args.kit),
            args.sha256,
            str(args.out),
            name,
        ]
        with (stage / "stdout.log").open("xb") as log:
            process = subprocess.Popen(
                cmd,
                start_new_session=True,
                stdout=log,
                stderr=subprocess.STDOUT,
                env={**os.environ, **ENV, "NANO_RUN_ID": args.approved_run},
            )
            try:
                rc = process.wait(timeout=remaining)
                require(rc == 0, f"{name} failed ({rc}), see {stage}/stdout.log")
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait(timeout=10)
        return read(stage / "result.json")

    status = schedule(launch, args.out, start + budget, http=True)
    require(status["status"] == "complete", "Ran out of time for the loopback check")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for name in ("prepare", "check", "run", "worker"):
        p = sub.add_parser(name)
        p.add_argument("model", type=Path)
        p.add_argument("kit", type=Path)
        if name == "prepare":
            for key in ("plan", "original", "reference", "wheel", "archive"):
                p.add_argument(key, type=Path)
            p.add_argument("--launcher", type=Path, default=Path("scripts/nano-4k.sh"))
            p.add_argument("--profile", type=Path, default=Path("configs/nano-4k.yaml"))
            continue
        p.add_argument("sha256")
        if name in ("run", "worker"):
            p.add_argument("out", type=Path)
        if name == "run":
            p.add_argument("--approved-run", required=True)
            p.add_argument("--stop-epoch", required=True, type=int)
        elif name == "worker":
            p.add_argument("arm", choices=("verify", *q.ARMS, "http"))
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args)
    elif args.mode == "run":
        supervise(args)
    else:
        verify(args.kit, args.sha256)
        if args.mode == "check":
            q.inputs(args.kit, args.model, verify=True)
            if os.getenv("VLLM_TARGET_DEVICE") == "cpu":
                from vllm.tokenizers.mistral import MistralTokenizer

                q.check_tokenizer(MistralTokenizer.from_pretrained(str(args.model)))
                print("Verified Tekken and chat template.")
            print("Verified kit, runtime lock, checkpoint and reference. No device execution.")
            return
        require(
            os.environ.get("NANO_RUN_ID") == args.out.name and all(os.getenv(k) == v for k, v in ENV.items()),
            "Worker requires the bounded controller",
        )
        if args.arm == "verify":
            _, _, identity = q.inputs(args.kit, args.model, verify=True)
            from vllm.tokenizers.mistral import MistralTokenizer

            q.check_tokenizer(MistralTokenizer.from_pretrained(str(args.model)))
            save(
                args.out / "verify" / "result.json",
                dict(stage="complete", identity=identity, manifest=args.sha256),
            )
            return
        receipt = read(args.out / "verify" / "result.json")
        require(receipt["manifest"] == args.sha256, "Changed manifest")
        if args.arm == "http":
            from vllm_cdna2.models.mistral5_nano.http_4k import smoke

            smoke(args.model, args.kit, args.out, receipt["identity"])
            return
        from vllm_cdna2.models.mistral5_nano.qualification_worker import run

        run(args.model, args.kit, args.out, args.arm, receipt["identity"])


if __name__ == "__main__":
    main()
