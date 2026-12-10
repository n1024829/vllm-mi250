import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import secrets
import time
from pathlib import Path

from . import campaign
from .io import read, rows
from .models import ROOT, checkpoint_check, models
from .report import analyse, export, verify_export
from .runtime import runtime
from .samples import fetch_samples, sample_plan


def launch(run):
    """Detach on the machine running this CLI. Call via SSH on the rental host."""
    read(run / "manifest.json")
    options = {"start_new_session": True} if os.name == "posix" else {
        "creationflags": subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP}
    with campaign.lock(run / "submission.lock"):
        with campaign.lock(run / "supervisor.lock"):
            if (run / "finished.json").exists():
                raise ValueError("Campaign already finished")
        for command in ("watchdog", "run"):
            if command == "watchdog":
                try:
                    with campaign.lock(run / "watchdog.lock"):
                        pass
                except ValueError:
                    continue  # Surviving watchdog after a supervisor interruption.
            submission = secrets.token_hex(12)
            with (run / f"{command}.log").open("ab") as handle:
                child = subprocess.Popen([sys.executable, "-m", "cdna2", command, "--run-dir", str(run)],
                                 cwd=ROOT, env=dict(os.environ, CDNA2_SUBMISSION=submission),
                                 stdin=subprocess.DEVNULL, stdout=handle,
                                 stderr=subprocess.STDOUT, **options)
            receipt = run / ("supervisor.json" if command == "run" else "watchdog-ready.json")
            until = time.monotonic() + 8
            while not receipt.exists() or read(receipt).get("submission") != submission:
                if child.poll() is not None or time.monotonic() >= until:
                    raise ValueError(f"{command} did not acquire its lock. Inspect {command}.log")
                time.sleep(.05)


def status(run):
    manifest = read(run / "manifest.json")
    counts = {}
    for trial in rows(run / "queue.jsonl"):
        result = campaign.completed(run, trial)
        value = result[1]["verdict"] if result else "pending"
        counts[value] = counts.get(value, 0) + 1
    heartbeat = run / "heartbeat.json"
    return {"campaign": manifest["config"]["campaign"], "simulated": manifest["simulated"],
            "counts": counts, "finished": (run / "finished.json").exists(),
            "export_failed": (run / "export-failed.json").exists(),
            "heartbeat": read(heartbeat) if heartbeat.exists() else None}


def simulation_config(gpus, seconds, reserve, target):
    deadline = dt.datetime.now(dt.timezone.utc) + dt.timedelta(seconds=seconds)
    return {"schema_version": 1, "campaign": target.name, "gpu_ids": list(range(gpus)),
            "stop_utc": deadline.isoformat(), "reserve_seconds": reserve, "max_retries": 1,
            "transfer_cap_bytes": 0, "sample_cap_bytes": 0, "sample_mode": "staged"}


def parser():
    cli = argparse.ArgumentParser(prog="cdna2")
    sub = cli.add_subparsers(dest="command", required=True)
    doctor = sub.add_parser("doctor", help="Inspect available tooling and optionally verify Mini")
    doctor.add_argument("--checkpoint", type=Path)
    doctor.add_argument("--verify-sha", action="store_true")
    prepare = sub.add_parser("prepare", help="List pinned metadata or retrieve bounded samples")
    prepare.add_argument("--output", type=Path)
    prepare.add_argument("--cap-bytes", type=int, default=0)
    prepare.add_argument("--headers-only", action="store_true")
    prepare.add_argument("--verify-samples", type=Path)
    plan = sub.add_parser("plan", help="Write an immutable campaign queue")
    plan.add_argument("--config", type=Path)
    plan.add_argument("--dry-run", action="store_true")
    plan.add_argument("--rehearsal", action="store_true")
    plan.add_argument("--gpus", type=int, choices=(1, 2), default=1)
    plan.add_argument("--seconds", type=int, default=60)
    plan.add_argument("--reserve", type=int, default=3)
    plan.add_argument("--run-dir", type=Path, required=True)
    for action in ("start", "run", "resume", "status", "watchdog", "analyse", "export"):
        cmd = sub.add_parser(action)
        cmd.add_argument("--run-dir", type=Path, required=True)
        if action == "export":
            cmd.add_argument("--output", type=Path, required=True)
    verify = sub.add_parser("verify-export", help="Check the archive sidecar and all members offline")
    verify.add_argument("archive", type=Path)
    return cli


def main(argv=None):
    args = parser().parse_args(argv)
    action = args.command
    try:
        if action == "verify-export":
            print(f"Verified {verify_export(args.archive)} members")
            return 0
        if action == "doctor":
            info = campaign.environment()
            info["runtime"] = runtime()
            if args.checkpoint:
                info["mini_missing_or_invalid"] = checkpoint_check(args.checkpoint, args.verify_sha)
            print(json.dumps(info, indent=2))
            return int(bool(info.get("mini_missing_or_invalid")))
        if action == "prepare":
            if args.verify_samples:
                from .sample_checks import prefixes
                if args.cap_bytes <= 0:
                    raise ValueError("Specify the byte cap for the staged sample pack")
                output = list(prefixes(args.verify_samples, args.cap_bytes))
                print(json.dumps(output, indent=2))
                return int(not output)
            if args.output:
                if args.cap_bytes <= 0:
                    raise ValueError("An explicit positive byte cap is required for range requests")
                records = fetch_samples(args.output, args.cap_bytes, headers_only=args.headers_only)
                print(json.dumps([{"model": record["model"], "status": record["status"],
                                   "error": record.get("error"), "tensors": len(record["tensors"])}
                                  for record in records], indent=2))
                return int(any(record["status"] != "captured" for record in records))
            print(json.dumps({"models": [{"id": model["id"], "revision": model["revision"],
                                          "weight_bytes": model["weight_bytes"]} for model in models().values()],
                              "sample_plan": sample_plan()}, indent=2))
            return 0
        run = args.run_dir.resolve()
        if action == "plan":
            if bool(args.config) == args.dry_run:
                raise ValueError("Supply exactly one of --config or --dry-run")
            config = (simulation_config(args.gpus, args.seconds, args.reserve, run)
                      if args.dry_run else read(args.config))
            jobs = campaign.initialise(run, config, args.dry_run, args.rehearsal)
            print(f"{len(jobs)} trials planned in {run}")
        elif action == "start":
            launch(run)
            print(f"Supervisor submitted for {run}")
        elif action in {"run", "resume"}:
            campaign.run_campaign(run)
            print(run / "report/summary.md")
        elif action == "watchdog":
            campaign.watchdog(run)
        elif action == "status":
            print(json.dumps(status(run), indent=2))
        elif action == "analyse":
            print(analyse(run))
        elif action == "export":
            print(export(run, args.output))
        return 0
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        print(f"cdna2 {action}: {error}", file=sys.stderr)
        return 2
