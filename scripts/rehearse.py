"""Exercise both CPU queues in fresh paths and reconstruct reports from public archives."""
import argparse
import csv
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cli(*args):
    return subprocess.run([sys.executable, "-m", "cdna2", *map(str, args)], cwd=ROOT, check=True,
                          capture_output=True, timeout=180, text=True).stdout.strip()


def rehearse(root, count):
    run = root / f"sim-{count}"
    archive = run.with_suffix(".zip")
    cli("plan", "--dry-run", "--rehearsal", "--gpus", count, "--seconds", 180, "--run-dir", run)
    cli("run", "--run-dir", run)
    status = json.loads(cli("status", "--run-dir", run))
    if (not status["simulated"] or not status["finished"] or status["counts"].get("failed") != 2
            or any(status["counts"].get(k) != 1 for k in ("oom", "timeout", "crash", "blocked"))
            or status["counts"].get("unsupported") != 3 - count):
        raise ValueError(f"Unexpected simulation results {status}")
    journal = (run / "events.jsonl").read_bytes()
    cli("resume", "--run-dir", run)
    if journal != (run / "events.jsonl").read_bytes():
        raise ValueError("Completed work reran")
    cli("analyse", "--run-dir", run)
    cli("export", "--run-dir", run, "--output", archive)
    verified = cli("verify-export", archive)
    with tempfile.TemporaryDirectory(dir=root) as tmp, zipfile.ZipFile(archive) as package:
        restored = Path(tmp)
        package.extractall(restored)
        cli("analyse", "--run-dir", restored)
        for report in (run / "report").iterdir():
            if report.read_bytes() != (restored / "report" / report.name).read_bytes():
                raise ValueError(f"Offline rebuild mismatch in {report.name}")
        with (restored / "report/comparisons.csv").open(encoding="utf-8", newline="") as handle:
            winners = [row["candidate"] for row in csv.DictReader(handle) if row["eligible"] == "True"]
        if winners != ["faster"]:
            raise ValueError("Failed or unpaired simulation qualified")
        for file in ("summary.md", "index.html"):
            text = (restored / "report" / file).read_text(encoding="utf-8")
            if not all(x in text for x in ("CPU-only simulation", "contamination", "timeout", "faster")):
                raise ValueError(f"Incomplete report {file}")
    print(f"Simulated GPUs {count}. {verified}. Reports byte-identical. {status['counts']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    for n in (1, 2):
        rehearse(root, n)
