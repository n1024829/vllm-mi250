"""Verify the sealed plans on Linux with temporary local extraction. No hardware required."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(path.read_bytes())


def verify(out, inputs, evidence, window):
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    if any((out / name).exists() for name in ("next.json", "schedule.json")):
        raise ValueError("Use a freshly packaged output directory")
    archive = out / "decode.tar.gz"
    checksum = sha256(archive.read_bytes()).hexdigest()
    assert (out / "decode.tar.gz.sha256").read_text().split() == [checksum, archive.name]
    env = dict(os.environ, PYTHONPATH=".:tests:scripts/mi210", PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1",
               UV_OFFLINE="1", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="")
    with TemporaryDirectory() as tmp:
        src = Path(tmp) / "src"
        with tarfile.open(archive) as f:
            f.extractall(src, filter="data")

        def run(*args):
            return subprocess.run([sys.executable, "-B", *args], cwd=src, env=env,
                                  check=True, stdout=subprocess.PIPE).stdout

        run("scripts/parity-handoff.py", "verify")
        for label in ("next", "seven", "focused", "standard-next", "standard-focused"):
            standard, focused = label.startswith("standard-"), label.endswith("focused")
            prefix = "standard-" if standard else ""
            flags = ["--reserve64-zero"]
            if not standard:
                flags.append("--short-eager")
            if focused:
                flags.append("--focused")
            if label == "seven":
                flags.append("--seven-hour")
            plan = run("scripts/mi210/decode_queue.py", "plan", inputs, *flags)
            (out / f"{label}.json").write_bytes(plan)
            current = json.loads(plan)
            old = read(evidence / "mi210-routine-1216" / f"{prefix}next.json")
            for k in ("site", "prediction_site", "fixed", "base_plan", "reasoning_plan", "component_plan"):
                assert current[k] == old[k]
            jobs = current["jobs"]
            assert jobs[:19] == old["jobs"][:19] and jobs[:27] == read(out / f"{prefix}next.json")["jobs"][:27]
            assert not current["execution_authorized"] and "fast_screen" not in current
            assert current["proposals"] == 7 and jobs[26]["name"] == "loop-down"
            if label == "seven":
                assert current["session_seconds"] == 25200 and len(jobs) == 35
                assert current["extras"] == [j["name"] for j in jobs[27:]] == [
                    "startup-audit", "expert-sensitivity", "rotate-8", "rotate-16", "rotate-1",
                    "prefetch-512", "prefetch-256", "weight-recheck"]
                prior = evidence / "mi210-loop-1216/final/next.json"
                assert sha256(prior.read_bytes()).hexdigest() == (
                    "2243f0dba51d5c6dc220e4079c5af8c6f93c4db064aa1e967391cc68d537abee")
                previous = read(prior)["jobs"]
                assert jobs[:27] == previous[:27] and jobs[28:34] == previous[33:] + previous[27:29]
            else:
                assert len(jobs) == (27 if focused else 37)
                historical = read(evidence / "cpu16/final" / f"{label}.json")
                assert jobs[:26] == historical["jobs"][:26]
                assert {j["name"]: j for j in historical["jobs"]} == {
                    j["name"]: j for j in jobs if j["name"] != "loop-down"}
                if not focused:
                    assert jobs[27:31] == old["jobs"][19:23] and jobs[33]["name"] == "expert-sensitivity"
            print(label, current["native_plan"], flush=True)
            path = out / f"{label}-rehearsal.json"
            run("scripts/mi210/rehearse_decode.py", inputs, path, *flags)
            result = read(path)
            assert result["rehearsal"] == "passed" and result["native_plan"] == current["native_plan"]
            assert result["synthetic"] and result["no_survivor_requests"] == 0 and not result["hardware_evidence"]
            assert result["repair_boundary"] == (None if focused else "loop-down") and result["controller_cases"] == 16
            assert result["host_checks"] == (label == "seven")
            assert not result["execution_authorized"] and list(result["synthetic_pairs"].values()) == [72, 72]
            print(label, result["synthetic_pairs"], flush=True)
        run("scripts/mi210/rehearse_prefetch.py", inputs, out / "prefetch-rehearsal.json",
            "--reserve64-zero", "--short-eager", "--focused")
        run("scripts/parity-handoff.py", "verify")
        from decode_forecast import forecast
        sys.path[:0] = [str(src), str(src / "tests"), str(src / "scripts/mi210")]
        import control
        import native
        from scripts.mi210 import decode_queue
        assert Path(decode_queue.__file__).resolve().is_relative_to(src)
        forecast(out, evidence, control.disposition, decode_queue.pair_admission,
                 native.SESSION_SECONDS, native.RESERVE_SECONDS, window)
    print("Verified extraction and all five plans", checksum)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--inputs", type=Path, default=ROOT / "runs/mi210-graph-only-20261214/inputs.private.json")
    cli.add_argument("--evidence", type=Path, default=ROOT / "runs")
    cli.add_argument("--window", type=int, default=7 * 3600, help="Scenario seconds including shutdown")
    args = cli.parse_args()
    verify(args.out.resolve(), args.inputs.resolve(), args.evidence.resolve(), args.window)
