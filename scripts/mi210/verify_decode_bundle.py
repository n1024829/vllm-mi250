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


def forecast(out, src):
    """Replay strict admission with measured gate durations and estimated component costs."""
    sys.path[:0] = [str(src), str(src / "tests"), str(src / "scripts/mi210")]
    import control
    import native

    prior = read(ROOT / "runs/mi210-routine-1216/schedule.json")
    full = read(out / "next.json")
    cap = native.SESSION_SECONDS - native.RESERVE_SECONDS
    result = dict(execution_authorized=False, hardware_evidence=False, native_plan=full["native_plan"],
                  work_seconds=cap, admission_margin_s=90, scenarios={})
    for name, old in prior["scenarios"].items():
        a = old["assumptions_minutes"]
        cost = {k: round(v * a["scale"]) for k, v in prior["historical_seconds"].items()}
        cost["reasoning-zero"] = prior["reasoning_zero_assumed_minutes"] * 60
        for k, v in a["savings"].items():
            cost[k] -= v * 60
        for k in ("decode-packed16", "decode-exact16", "expert-verifier", "prefetch-512", "prefetch-256"):
            cost[k] = a["component"] * 60
        for n in (1, 2):
            cost[f"expert-routes-c{n}"] = cost[f"mini-routes-c{n}"]
            cost[f"expert-dspark-c{n}"] = cost[f"predict-dspark-c{n}"] = a["prediction"] * 60
        now, states, elapsed, window = a["setup"] * 60, {}, 0, 0
        for job in full["jobs"]:
            key = job["name"]
            assert 0 < cost[key] <= job["seconds"]
            window = max(window, elapsed + job["seconds"] + 91)
            elapsed += cost[key]
            action = control.disposition(job, states, now, cap, 90)
            if action == "ready":
                now += cost[key]
                action = "pass"
            states[key] = dict(state=action, end_s=now, estimated_s=cost[key], fresh_window_s=window)
        result["scenarios"][name] = dict(assumptions_minutes=a, states=states, end_s=now,
            admitted=sum(s["state"] == "pass" for s in states.values()))
        print(name, states["expert-dspark-c2"], result["scenarios"][name]["admitted"], now, flush=True)
    (out / "schedule.json").write_text(json.dumps(result, indent=2) + "\n")


def verify(out, inputs):
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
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
            old = read(ROOT / "runs/mi210-routine-1216" / f"{prefix}next.json")
            for k in ("site", "prediction_site", "fixed", "base_plan", "reasoning_plan", "component_plan"):
                assert current[k] == old[k]
            jobs = current["jobs"]
            assert jobs[:19] == old["jobs"][:19] and jobs[:26] == read(out / f"{prefix}next.json")["jobs"][:26]
            assert not current["execution_authorized"] and "fast_screen" not in current
            assert current["proposals"] == 7 and len(jobs) == (26 if focused else 35)
            if not focused:
                assert jobs[26:30] == old["jobs"][19:23]
            print(label, current["native_plan"], flush=True)
            path = out / f"{label}-rehearsal.json"
            run("scripts/mi210/rehearse_decode.py", inputs, path, *flags)
            result = read(path)
            assert result["rehearsal"] == "passed" and result["native_plan"] == current["native_plan"]
            print(label, result["synthetic_pairs"], flush=True)
        run("scripts/mi210/rehearse_prefetch.py", inputs, out / "prefetch-rehearsal.json",
            "--reserve64-zero", "--short-eager", "--focused")
        run("scripts/parity-handoff.py", "verify")
        forecast(out, src)
    print("Verified extraction and both plans", checksum)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--inputs", type=Path, default=ROOT / "runs/mi210-graph-only-20261214/inputs.private.json")
    args = cli.parse_args()
    verify(args.out.resolve(), args.inputs.resolve())
