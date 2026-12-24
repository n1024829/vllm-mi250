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
from vllm_cdna2.models.mistral5_nano import performance
from vllm_cdna2.models.mistral5_nano import qualification as q
from vllm_cdna2.models.mistral5_nano.nano_full import require

MODULE = "vllm_cdna2.models.mistral5_nano.run_4k"
ENV = dict(
    VLLM_CDNA2_ENABLE="1",
    VLLM_CDNA2_PROFILE="default",
    VLLM_CDNA2_NANO="1",
    VLLM_CDNA2_NANO_4K="1",
    VLLM_CDNA2_NANO_FUSION="off",
    VLLM_CDNA2_NANO_GRAPH_WRITER="0",
    VLLM_CDNA2_NANO_C4="0",
    VLLM_CDNA2_NANO_C4_REFERENCE="0",
    VLLM_CDNA2_NANO_INDEX="scalar",
    VLLM_PLUGINS="vllm_cdna2",
    VLLM_ENABLE_V1_MULTIPROCESSING="0",
    VLLM_ROCM_USE_AITER="0",
    VLLM_NO_USAGE_STATS="1",
    VLLM_USE_RUST_FRONTEND="0",
    VLLM_HOST_IP="127.0.0.1",
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    ATEN_CPU_CAPABILITY="avx2",
    ROCR_VISIBLE_DEVICES="0",
)


def worker_environment():
    """Preserve device isolation in the allocated process and all nested workers."""
    keys = ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")
    selected = {k: os.environ[k] for k in keys if k in os.environ}
    if not selected:
        require(not os.environ.get("SLURM_JOB_ID"), "Missing Slurm device assignment")
        return ENV.copy()
    # An empty mask hides devices. Never turn that into access to device zero.
    require(any(value.strip() for value in selected.values()), "No visible device assigned")
    env = ENV.copy()
    del env["ROCR_VISIBLE_DEVICES"]
    env.update(selected)
    return env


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


# Keep enough time for an independent second target even if MTP runs slowly.
TARGET_RESERVE = 16 * 60
HTTP_MIN = 12 * 60
MTP_MIN = 12 * 60
CLEANUP = 30


def schedule(launch, root, deadline, clock=time.monotonic, *, focus=None):
    outputs = {}
    status = dict(
        status="running",
        order=[],
        attempted_order=[],
        production_enabled=False,
        seconds={},
        target_checks="pending",
        http="pending",
        mtp="pending",
    )

    def execute(name, reserve=0, cap=None):
        started = clock()
        remaining = deadline - started
        limit = min(remaining - reserve, cap if cap is not None else remaining)
        status.update(stage=name, remaining_seconds=int(remaining), timeout_seconds=int(limit))
        save(root / "status.json", status)
        minimum = {"verify": 1, "http": HTTP_MIN}.get(name, 480)
        require(limit >= minimum, f"Insufficient time for {name}")
        status["attempted_order"].append(name)
        save(root / "status.json", status)
        try:
            result = launch(name, limit)
        finally:
            completed = clock()
            status["seconds"][name] = completed - started
        require(completed <= started + limit, f"Late stage: {name}")
        if name.startswith("mtp") and result["stage"] == "rejected":
            status.update(mtp="rejected", mtp_failure=result["failure"])
            return False
        require(result["stage"] == "complete", f"Incomplete stage: {name}")
        if name in q.ARMS:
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
        return True

    try:
        if focus:
            # A diagnostic must exercise the originally affected stage with
            # fresh controls. Never combine two builds into one qualification.
            require(focus in (*q.ARMS, "http"), "Invalid diagnostic focus")
            status["focus"] = focus
            execute("verify", reserve=480, cap=600)
            execute("target-1", reserve=0 if focus == "target-1" else (HTTP_MIN if focus == "http" else 480))
            if focus != "target-1":
                require(execute(focus), "Draft rejected during diagnostic")
            if focus == "target-2":
                require(
                    outputs[focus]["passes"][0]["digest"] == outputs["target-1"]["passes"][0]["digest"]
                    and outputs[focus]["boundary"] == outputs["target-1"]["boundary"],
                    "Restart drift",
                )
            status.update(status="diagnostic", diagnostic_passed=True)
            return status
        execute("verify", reserve=480 + TARGET_RESERVE + HTTP_MIN, cap=600)
        execute("target-1", reserve=TARGET_RESERVE + HTTP_MIN)
        execute("http", reserve=TARGET_RESERVE, cap=1200)
        status["http"] = "passed"
        # Only start the comparison if both directions fit. A cleanly rejected
        # draft never gets a second attempt. Fatal device/process errors propagate.
        pool = deadline - clock() - TARGET_RESERVE - CLEANUP
        if pool >= 2 * MTP_MIN:
            status["mtp"] = "running"
            try:
                if execute("mtp-1", reserve=TARGET_RESERVE + CLEANUP, cap=pool / 2):
                    if execute("mtp-2", reserve=TARGET_RESERVE + CLEANUP):
                        status["mtp"] = "paired"
            except subprocess.TimeoutExpired:
                # launch() has terminated and reaped the isolated process.
                status.update(mtp="timed out", mtp_failure=status["stage"])
        else:
            status["mtp"] = "insufficient time for both orders"
        execute("target-2")
        first, second = outputs["target-1"], outputs["target-2"]
        require(first["boundary"] == second["boundary"], "Cross-launch 4K drift")
        require(first["passes"][0]["digest"] == second["passes"][0]["digest"], "Cross-launch target drift")
        status.update(target_checks="passed", boundary=first["boundary"])
        if status["mtp"] == "paired":
            status.update(q.paired(outputs))
            status.update(status="complete")
        else:
            status.update(status="incomplete")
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
    campaign = getattr(args, "campaign", None)
    budget = min(115 * 60 if campaign else q.WORK_SECONDS, args.stop_epoch - time.time() - 300)
    require(budget >= 480, "No startup allowance before shutdown reserve")
    args.out.mkdir(parents=True)

    def interrupt(*_):
        raise InterruptedError("Controller interrupted")

    signal.signal(signal.SIGTERM, interrupt)

    def left():
        return min(start + budget - time.monotonic(), args.stop_epoch - time.time() - 300)

    def launch(name, remaining, mode="eager", level=None):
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
        if level:
            cmd.extend(["--level", level, "--variant", mode])
        with (stage / "stdout.log").open("xb") as log:
            process = subprocess.Popen(
                cmd,
                start_new_session=True,
                stdout=log,
                stderr=subprocess.STDOUT,
                env={
                    **os.environ,
                    **worker_environment(),
                    **dict.fromkeys(getattr(performance, "KERNEL_FLAGS", ()), "0"),
                    **performance.flags(mode),
                    "NANO_RUN_ID": args.approved_run,
                },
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
                        try:
                            process.wait(timeout=10)
                        except subprocess.TimeoutExpired as exc:
                            raise RuntimeError("Worker could not be reaped") from exc
        return read(stage / "result.json")

    if campaign:
        verify(args.kit, args.sha256)
        require(
            sha(args.kit / "reference.json") == performance.REFERENCE_SHA256, "Changed campaign reference"
        )
        wheel = args.kit / read(args.kit / "manifest.json")["wheel"]

        def references():
            receipt = read(args.out / "verify" / "result.json")
            return q.worker_inputs(args.kit, args.model, receipt["identity"])[1]

        status = performance.schedule(
            launch, args.out, left, campaign, performance.available(wheel), args.sha256, references
        )
        if status["status"] not in ("screened", "complete"):
            sys.exit(1)
        return
    status = schedule(launch, args.out, start + budget, focus=args.focus)
    if status["status"] == "diagnostic":
        return
    require(status["status"] == "complete", f"Target checks passed. MTP comparison {status['mtp']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for name in ("prepare", "check", "run", "worker", "mini", "check-mini"):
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
        if name in ("run", "worker", "mini"):
            p.add_argument("out", type=Path)
        if name == "run":
            group = p.add_mutually_exclusive_group()
            group.add_argument("--focus", choices=(*q.ARMS, "http"))
            group.add_argument("--campaign")
            p.add_argument("--approved-run", required=True)
            p.add_argument("--stop-epoch", required=True, type=int)
        elif name == "worker":
            p.add_argument(
                "arm",
                choices=(
                    "verify",
                    *q.ARMS,
                    "http",
                    *(f"{m}-{i}" for m in performance.VARIANTS for i in (1, 2)),
                ),
            )
            p.add_argument("--variant", choices=performance.VARIANTS)
            p.add_argument("--level", choices=("screen", "qualify"))
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args)
    elif args.mode == "run":
        supervise(args)
    else:
        verify(args.kit, args.sha256)
        if args.mode in ("mini", "check-mini"):
            from vllm_cdna2.models.mistral5_nano import mini_4k

            if args.mode == "check-mini":
                mini_4k.preflight(args.model)
            else:
                mini_4k.run(args.model, args.out, boundaries=os.getenv("MINI_BOUNDARIES") == "1")
            return
        if args.mode == "check":
            q.inputs(args.kit, args.model, verify=True)
            wheel = args.kit / read(args.kit / "manifest.json")["wheel"]
            print(
                "Nano candidate declarations",
                dict(zip(performance.FLAGS, performance.available(wheel), strict=True)),
            )
            if os.getenv("VLLM_TARGET_DEVICE") == "cpu":
                q.check_mount(args.model)
                q.check_renderers(args.model)
                print("Verified both engine configurations, completion and chat renderers.")
            print("Verified kit, runtime lock, checkpoint and reference. No device execution.")
            return
        require(
            os.environ.get("NANO_RUN_ID") == args.out.name
            and all(os.getenv(k) == v for k, v in worker_environment().items()),
            "Worker requires the bounded controller",
        )
        flags = performance.flags(args.variant or "eager")
        require(
            all(os.getenv(k, "0") == flags.get(k, "0") for k in performance.KERNEL_FLAGS),
            "Wrong kernel flags",
        )
        require(all(os.getenv(k) == v for k, v in flags.items()), "Wrong candidate flags")
        if args.variant:
            require(
                args.level and args.arm in ("verify", "http", args.variant + "-1", args.variant + "-2"),
                "Unexpected target-only arm",
            )
        else:
            require(not args.level and args.arm in ("verify", "http", *q.ARMS), "Unknown legacy arm")
        if args.arm == "verify":
            _, _, identity = q.inputs(args.kit, args.model, verify=True)
            from vllm.tokenizers.registry import get_tokenizer

            q.check_mount(args.model)
            q.check_tokenizer(get_tokenizer(str(q.TOKENIZER), tokenizer_mode="mistral"))
            save(
                args.out / "verify" / "result.json",
                dict(stage="complete", arm=args.arm, identity=identity, manifest=args.sha256),
            )
            return
        receipt = read(args.out / "verify" / "result.json")
        require(receipt["manifest"] == args.sha256, "Changed manifest")
        try:
            if args.arm == "http":
                from vllm_cdna2.models.mistral5_nano.http_4k import smoke

                smoke(
                    args.model,
                    args.kit,
                    args.out,
                    receipt["identity"],
                    control=f"{args.variant}-1" if args.variant else "target-1",
                    manifest=args.sha256,
                    arm=args.arm,
                    flags=flags,
                )
            else:
                from vllm_cdna2.models.mistral5_nano.qualification_worker import run

                run(
                    args.model,
                    args.kit,
                    args.out,
                    args.arm,
                    receipt["identity"],
                    mode=args.variant,
                    level=args.level,
                    manifest=args.sha256,
                )
        except (ValueError, ImportError, AssertionError) as exc:
            # An explicit, inspectable rejection is distinct from an unknown
            # process exit, a hung kernel or a lost device.
            import traceback

            traceback.print_exc()
            save(
                args.out / args.arm / "result.json",
                dict(
                    stage="rejected",
                    arm=args.arm,
                    failure=f"{type(exc).__name__}: {exc}",
                    manifest=args.sha256,
                ),
            )
            if not args.variant and not args.arm.startswith("mtp"):
                raise


if __name__ == "__main__":
    main()
