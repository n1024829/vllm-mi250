"""Verify both sealed plans on Linux with temporary local extraction. No hardware required."""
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
        for label in ("next", "focused", "standard-next", "standard-focused"):
            standard, focused = label.startswith("standard-"), label.endswith("focused")
            prefix = "standard-" if standard else ""
            flags = ["--reserve64-zero"]
            if not standard:
                flags.append("--short-eager")
            if focused:
                flags.append("--focused")
            plan = run("scripts/mi210/decode_queue.py", "plan", inputs, *flags)
            (out / f"{label}.json").write_bytes(plan)
            current = json.loads(plan)
            old = read(evidence / "mi210-routine-1216" / f"{prefix}next.json")
            for k in ("site", "prediction_site", "fixed", "base_plan", "reasoning_plan", "component_plan"):
                assert current[k] == old[k]
            jobs = current["jobs"]
            assert jobs[:19] == old["jobs"][:19] and jobs[:26] == read(out / f"{prefix}next.json")["jobs"][:26]
            assert not current["execution_authorized"] and "fast_screen" not in current
            assert current["proposals"] == 7 and len(jobs) == (26 if focused else 36)
            historical = read(evidence / "mi210-decode-1216" / f"{label}.json")
            assert {j["name"]: j for j in historical["jobs"]} == {
                j["name"]: j for j in jobs if j["name"] != "expert-sensitivity"}
            if not focused:
                assert jobs[26:30] == old["jobs"][19:23]
            print(label, current["native_plan"], flush=True)
            path = out / f"{label}-rehearsal.json"
            run("scripts/mi210/rehearse_decode.py", inputs, path, *flags)
            result = read(path)
            assert result["rehearsal"] == "passed" and result["native_plan"] == current["native_plan"]
            assert result["synthetic"] and result["no_survivor_requests"] == 0 and not result["hardware_evidence"]
            assert result["repair_boundary"] == (None if focused else "decode-exact16")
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
    print("Verified extraction and both plans", checksum)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--inputs", type=Path, default=ROOT / "runs/mi210-graph-only-20261214/inputs.private.json")
    cli.add_argument("--evidence", type=Path, default=ROOT / "runs")
    cli.add_argument("--window", type=int, default=8 * 3600, help="Total authorised seconds including shutdown")
    args = cli.parse_args()
    verify(args.out.resolve(), args.inputs.resolve(), args.evidence.resolve(), args.window)
