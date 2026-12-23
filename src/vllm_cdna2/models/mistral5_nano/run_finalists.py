"""Prepare or verify a CPU-only kit. Only 'run --approved-mi210' starts a worker."""

import argparse
import json
import multiprocessing
import re
import shutil
from pathlib import Path
from zipfile import ZipFile

from vllm_cdna2 import runtime
from vllm_cdna2.io import append, read, save, sha
from vllm_cdna2.models.mistral5_nano.finalists import CASES, ORDERS, SCREEN, TRIALS, WARMUPS, schedule
from vllm_cdna2.models.mistral5_nano.nano_full import require
from vllm_cdna2.models.mistral5_nano.run_4k import verify_wheel

TIMEOUT = 45 * 60


def manifest(wheel, report, commit):
    require(re.fullmatch(r"[0-9a-f]{40}", commit), "Expected full runner commit")
    require(re.fullmatch(r"vllm_cdna2-[a-zA-Z0-9_.-]+\.whl", wheel.name), "Wrong wheel name")
    with ZipFile(wheel) as archive:
        for module in ("run_finalists", "finalists", "finalist_device"):
            require(f"vllm_cdna2/models/mistral5_nano/{module}.py" in archive.namelist(), "Missing runner")
    verify_wheel(wheel)
    return dict(
        commit=commit,
        wheel=wheel.name,
        wheel_sha256=sha(wheel),
        screen=SCREEN,
        report_sha256=sha(report),
        image=runtime.runtime()["stock_image"],
        plan=schedule(read(report)),
        cases={k: list(v) for k, v in CASES.items()},
        orders={k: list(v) for k, v in ORDERS.items()},
        trials_per_order=TRIALS,
        warmups=WARMUPS,
        timeout_seconds=TIMEOUT,
        scope="synthetic_ordered_tp1_components",
    )


def prepare(kit, wheel, report, commit):
    data = manifest(wheel, report, commit)
    kit.mkdir(parents=True)
    shutil.copyfile(wheel, kit / wheel.name)
    shutil.copyfile(report, kit / "verified.json")
    path = kit / "manifest.json"
    save(path, data)
    return sha(path)


def verify(kit, checksum):
    path = kit / "manifest.json"
    require(sha(path) == checksum, "Manifest checksum mismatch")
    data = read(path)
    wheel = data["wheel"]
    require(
        not kit.is_symlink()
        and {p.name for p in kit.iterdir()} == {wheel, "manifest.json", "verified.json"}
        and all(p.is_file() and not p.is_symlink() for p in kit.iterdir()),
        "Unexpected kit contents",
    )
    require(data == manifest(kit / wheel, kit / "verified.json", data["commit"]), "Kit changed")
    return data


def worker(kit, checksum, out):
    from vllm_cdna2.models.mistral5_nano.finalist_device import execute

    data = verify(kit, checksum)
    result = execute(data["plan"], lambda event: append(out / "events.jsonl", event))
    save(out / "results.json", dict(manifest_sha256=checksum, manifest=data, **result))


def run(kit, checksum, out):
    out.mkdir(parents=True)
    status = dict(manifest_sha256=checksum, status="running")
    save(out / "status.json", status)
    proc = multiprocessing.get_context("spawn").Process(target=worker, args=(kit, checksum, out))
    try:
        proc.start()
        proc.join(TIMEOUT)
        if proc.is_alive():
            raise TimeoutError("MI210/MI250 component screen exceeded 45 minutes")
        require(proc.exitcode == 0 and (out / "results.json").is_file(), "Incomplete qualification")
    except BaseException:
        if proc.is_alive():
            proc.kill()
            proc.join()
        save(out / "status.json", dict(status, status="failed"))
        raise
    save(out / "status.json", dict(status, status="complete"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("prepare", "verify", "run"):
        cmd = commands.add_parser(action)
        cmd.add_argument("--kit", type=Path, required=True)
        if action == "prepare":
            cmd.add_argument("--wheel", type=Path, required=True)
            cmd.add_argument("--report", type=Path, required=True)
            cmd.add_argument("--commit", required=True)
        else:
            cmd.add_argument("--sha256", required=True)
        if action == "run":
            cmd.add_argument("--out", type=Path, required=True)
            cmd.add_argument("--approved-mi210", action="store_true", required=True)
    args = parser.parse_args(argv)
    checksum = (
        args.sha256 if args.action != "prepare" else prepare(args.kit, args.wheel, args.report, args.commit)
    )
    data = verify(args.kit, checksum)
    print(json.dumps(dict(manifest_sha256=checksum, plans=len(data["plan"]["plans"]), cases=data["cases"])))
    if args.action == "run" and args.approved_mi210:
        run(args.kit, checksum, args.out)


if __name__ == "__main__":
    main()
