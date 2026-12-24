"""Host-side session coordinator. Uses only Python's standard library. Never provisions a GPU."""

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from zipfile import ZipFile

MINUTE = 60
RESERVE = 5 * MINUTE
MINI = 20 * MINUTE
MAX_SESSION = 150 * MINUTE
# Full rerun when possible. Otherwise replay the affected stage with a fresh A1.
FOCUS_MIN = {"target-1": 22, "http": 34, "target-2": 38, "mtp-1": 36, "mtp-2": 36}
PACKAGE = "vllm_cdna2/models/mistral5_nano/"
PATCHABLE = {
    PACKAGE + name + ".py"
    for name in (
        "candidate",
        "decode_graph",
        "prefill",
        "prefill_attention",
        "integration",
        "model",
        "weights",
        "sparse",
        "ops",
        "ordered_attention",
        "ordered_graph",
        "ordered_device",
        "ordered_fusion",
        "ordered_softmax",
        "ordered_experiment",
        "ordered_fp32",
        "ordered_mv",
        "ordered_mx",
        "ordered_panel",
        "ordered_router",
        "ordered_sigmoid",
    )
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf8")
    os.replace(temporary, path)


def verify_kit(folder, checksum):
    manifest = folder / "manifest.json"
    require(
        not folder.is_symlink() and not manifest.is_symlink() and sha(manifest) == checksum, "Wrong manifest"
    )
    data = read(manifest)
    wheel = data["wheel"]
    require(re.fullmatch(r"vllm_cdna2-[a-zA-Z0-9_.-]+\.whl", wheel), "Invalid wheel")
    names = {wheel, "nano-4k.sh", "nano-4k.yaml", "nano-plan.json", "reference.json", "original.json"}
    require(
        set(data["files"]) == names and {p.name for p in folder.iterdir()} == names | {"manifest.json"},
        "Unexpected kit contents",
    )
    for name, expected in data["files"].items():
        path = folder / name
        require(
            not path.is_symlink() and path.is_file() and sha(path) == expected, "Changed kit file: " + name
        )
    with ZipFile(folder / wheel) as archive:
        require(
            len(archive.namelist()) == len(set(archive.namelist())) and archive.testzip() is None,
            "Invalid wheel",
        )
        require(
            archive.read(PACKAGE + "session.py") == Path(__file__).read_bytes(), "Wrong session controller"
        )
    return data


def compare_fix(original, base_sha, candidate, new_sha):
    old = verify_kit(original, base_sha)
    new = verify_kit(candidate, new_sha)
    wheel = old["wheel"]
    require(new["wheel"] == wheel, "Changed distribution")
    for manifest in (old, new):
        manifest["files"].pop(wheel)
    require(old == new, "A repair must retain the same lock, profile, launcher and references")
    with ZipFile(original / wheel) as a, ZipFile(candidate / wheel) as b:
        require(set(a.namelist()) == set(b.namelist()), "Changed wheel layout")
        diff = sorted(
            p for p in a.namelist() if not p.endswith(".dist-info/RECORD") and a.read(p) != b.read(p)
        )
    require(diff and set(diff) <= PATCHABLE, f"Expected a Nano implementation-only repair, got {diff}")
    return diff


def approve(root, checksum, event, cpu_passed):
    # Trusted operator only. The drop directory is never mounted into a worker.
    request = root / "repair-request.json"
    require(cpu_passed and sha(request) == event, "CPU review or failure identity missing")
    data = read(request)
    require(
        read(root / "session.json")["status"] == "running" and time.time() < data["stop_epoch"],
        "Closed session",
    )
    candidate = root / "inbox" / "kit"
    diff = compare_fix(Path(data["base"]), data["manifest"], candidate, checksum)
    receipt = root / "approved-fix.json"
    require(not receipt.exists(), "Only one fix")
    save(receipt, dict(request=event, manifest=checksum, files=diff, cpu_passed=True))
    print("Released for this session only", diff, flush=True)


def accept(root, base, checksum):
    receipt = root / "approved-fix.json"
    if not receipt.exists():
        return None
    decision = read(receipt)
    require(
        decision["request"] == sha(root / "repair-request.json") and decision["cpu_passed"] is True,
        "Stale fix",
    )
    new_sha = decision["manifest"]
    candidate = root / "replacement"
    shutil.copytree(root / "inbox" / "kit", candidate, symlinks=True)
    require(compare_fix(base, checksum, candidate, new_sha) == decision["files"], "Changed repair")
    return candidate, new_sha


def retry_plan(stage, left):
    # left is work time after withholding the provider reserve.
    if left >= (82 if stage.startswith("mtp") else 55) * MINUTE:
        return "full"
    if left >= FOCUS_MIN[stage] * MINUTE:
        return stage
    return None


def coordinate(root, launch, release, left, sleep=time.sleep):
    """One original, one independent Mini job and at most one corrected Nano attempt."""
    state = dict(status="running", order=[], production_enabled=False, retest="not needed")
    report = root / "session.json"

    def job(name, budget, **kwargs):
        require(budget > 0, "No time left")
        state.update(active=name, work_seconds_left=int(left()), allowance=int(budget))
        save(report, state)
        result = launch(name, int(budget), **kwargs)
        state["order"].append(name)
        state[name] = result
        require(left() >= 0, "Work deadline passed")
        return result

    try:
        budget = min(85 * MINUTE, left() - MINI - 90)
        require(budget >= 45 * MINUTE, "Insufficient time to start both models")
        first = job("nano", budget)
        failure = first.get("repair")
        if failure:
            state["retest"] = "awaiting approved fix"
        mini = job("mini", min(MINI, left()))
        if failure:
            # The operator normally works throughout Mini. Limit idle time and
            # do not wait past the last useful opportunity to replay this stage.
            state.update(active="handoff")
            save(report, state)
            until = max(left() - 300, FOCUS_MIN[failure] * MINUTE)
            while True:
                plan = retry_plan(failure, left())
                if not plan:
                    state["retest"] = "insufficient time"
                    break
                fixed = release()
                if fixed:
                    plan = retry_plan(failure, left())
                    if not plan:
                        state["retest"] = "insufficient time"
                        break
                    state["retest"] = plan
                    job(
                        "retry", min(85 * MINUTE, left()), fixed=fixed, focus=None if plan == "full" else plan
                    )
                    break
                if left() <= until or (root / "skip-fix").exists():
                    state["retest"] = "no approved fix"
                    break
                sleep(min(2, max(0, left() - until)))
        final = state.get("retry", first)
        state["target_checks"] = final.get("target_checks", "incomplete")
        state["status"] = (
            "complete" if final["status"] == "complete" and mini["status"] == "complete" else "incomplete"
        )
        state["active"] = None
    except BaseException as exc:
        state.update(status="stopped", failure=str(exc))
        raise
    finally:
        save(report, state)
    return state


def campaign_minutes(campaign):
    if campaign == "screen-all":
        return 98
    # First-use and warm 4K requests on all four engines, plus two mixed runs.
    return 90 if campaign.startswith("qualify-") else 48


def campaign_queue(root, launch, release, left, campaign, fallback):
    """No idle polling. Only a classified rejection can open one repair window."""
    state = dict(status="running", campaign=campaign, attempted_order=[], order=[], production_enabled=False)
    report = root / "session.json"

    def job(name, plan=None, fixed=None):
        budget = int(min(MINI if name == "mini" else 115 * MINUTE, left()))
        require(budget > 0, "Work deadline")
        state["attempted_order"].append(name)
        state.update(active=name, allowance=budget)
        save(report, state)
        result = launch(name, budget, fixed=fixed, plan=plan)
        state[name] = result
        require(left() >= 0, "Work deadline passed")
        if result["status"] in ("complete", "screened"):
            state["order"].append(name)
        return result

    try:
        require(left() >= campaign_minutes(campaign) * MINUTE, "Insufficient campaign time")
        last = job("nano", campaign)
        if last["status"] == "rejected":
            fixed = release()
            if fixed is None and fallback and left() >= MINI:
                job("mini")
                fixed = release()
            if fixed is None:
                state["retest"] = "no approved fix"
            elif left() >= campaign_minutes(campaign) * MINUTE:
                last = job("retry", campaign, fixed)
            elif campaign == "screen-all" and left() >= 48 * MINUTE:
                # After a late rejection compare just that candidate against
                # fresh controls. Never promote this to a full matrix result.
                mode, order = last["stage"].split("-")
                require(
                    mode in ("eager", "graph", "prefill", "combined") and order in ("1", "2"),
                    "Invalid failed screen arm",
                )
                # If the control failed, rerun it with the first candidate.
                plan = "screen-" + ("graph" if mode == "eager" else mode)
                job("diagnostic", plan, fixed)
                state["retest"] = plan + " only"
            elif campaign.startswith("qualify-") and left() >= 48 * MINUTE:
                job("diagnostic", campaign.replace("qualify-", "screen-"), fixed)
                state["retest"] = "screen only"
            else:
                state["retest"] = "insufficient time"
        state.update(status=last["status"], active=None)
        return state
    except BaseException as exc:
        state.update(status="stopped", failure=str(exc))
        raise
    finally:
        save(report, state)


def run(args):
    def interrupt(*_):
        raise InterruptedError("Session interrupted")

    start = time.monotonic()
    wall = time.time()
    require(
        sys.platform == "linux" and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}", args.run_id),
        "Expected Linux and a new approved ID",
    )
    require(0 < args.stop_epoch - wall <= MAX_SESSION, "Use the provider cutoff within 150 minutes")
    # io.save creates private (0600) evidence in the stock rootful container.
    require(os.geteuid() == 0, "Use a root session on the dedicated Docker host to read worker evidence")
    signal.signal(signal.SIGTERM, interrupt)
    campaign = getattr(args, "campaign", None)
    fallback = getattr(args, "mini_boundaries", False)
    require(not fallback or campaign, "Mini boundaries require campaign")
    if campaign:
        require(args.stop_epoch - wall <= 120 * MINUTE, "Campaign exceeds 120 minutes")
    base = args.kit.resolve(strict=True)
    verify_kit(base, args.sha256)
    nano, mini, output = (path.resolve(strict=True) for path in (args.nano, args.mini, args.evidence))
    require(
        all(p.is_dir() for p in (nano, mini, output)) and nano != mini, "Expected separate staged directories"
    )
    require(
        all(output != p and p not in output.parents for p in (nano, mini, base)), "Evidence inside inputs"
    )
    root = output / args.run_id
    root.mkdir(mode=0o700)
    (root / "inbox").mkdir()
    jobs = root / "jobs"
    jobs.mkdir()
    # Keep launcher cleanup (90s grace + 40s TERM + 10s KILL) outside the shutdown reserve.
    reserve = RESERVE + (140 if campaign else 0)
    deadline = start + (args.stop_epoch - wall) - reserve

    def left():
        return min(deadline - time.monotonic(), args.stop_epoch - time.time() - reserve)

    def announce(stage, marker):
        request = root / "repair-request.json"
        if request.exists():
            require(read(request)["stage"] == stage, "Multiple Nano failures need independent review")
            return
        save(
            request,
            dict(
                run_id=args.run_id,
                base=str(base),
                manifest=args.sha256,
                stop_epoch=args.stop_epoch,
                stage=stage,
                evidence=str(marker.relative_to(root)),
                failure=read(marker),
            ),
        )
        print("NANO REPAIR REQUEST", request, sha(request), flush=True)

    def launch(name, budget, *, fixed=None, focus=None, plan=None):
        kit, checksum = fixed or (base, args.sha256)
        job_id = args.run_id + "-" + name
        workspace = jobs / name
        workspace.mkdir()
        result = workspace / job_id
        is_mini = name == "mini"
        mode = "approved-mini" if is_mini else "approved-probe" if focus else "approved-run"
        if campaign:
            mode = "approved-boundaries" if is_mini else "approved-performance"
        # Inner launcher subtracts four minutes for Mini and five for Nano.
        stop = min(args.stop_epoch, int(time.time() + min(budget, left()) + (240 if is_mini else RESERVE)))
        cmd = [
            "bash",
            str(base / "nano-4k.sh"),
            mode,
            str(mini if is_mini else nano),
            str(kit),
            checksum,
            str(workspace),
            job_id,
            str(stop),
        ]
        if focus or plan:
            cmd.append(focus or plan)
        print(name, "work seconds", budget, flush=True)
        with (root / (name + ".log")).open("xb") as log:
            end = time.monotonic() + budget + 90
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                while proc.poll() is None:
                    require(time.monotonic() < end and left() > -90, "Launcher exceeded cleanup deadline")
                    if campaign and name == "nano" and not (root / "repair-request.json").exists():
                        if (result / "status.json").exists():
                            stage = read(result / "status.json").get("stage")
                            if stage and (result / stage / "failure.json").exists():
                                announce(stage, result / stage / "failure.json")
                    elif not campaign and name == "nano" and not (root / "repair-request.json").exists():
                        for stage in FOCUS_MIN:
                            marker = result / stage / "result.json"
                            if (result / stage / "failure.json").exists():
                                announce(stage, result / stage / "failure.json")
                                break
                            if marker.exists() and read(marker)["stage"] == "rejected":
                                announce(stage, marker)
                                break
                    time.sleep(1)
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=40)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait(timeout=10)
        if is_mini:
            require(proc.returncode == 0, "Mini infrastructure failure")
            outcome = read(result / "result.json")["stage"]
            require(outcome in ("complete", "rejected"), "Invalid Mini result")
            return dict(status=outcome, manifest=checksum)
        status = read(result / "status.json")
        if campaign:
            outcome = status["status"]
            require(
                status["manifest"] == checksum
                and status["campaign"] == plan
                and (proc.returncode, outcome)
                in ((0, "complete"), (0, "screened"), (1, "incomplete"), (1, "skipped"), (1, "rejected")),
                "Unclassified campaign failure",
            )
            if outcome == "rejected":
                stage = status["stage"]
                marker = result / stage / "result.json"
                rejection = read(marker)
                require(
                    rejection["stage"] == "rejected"
                    and rejection["manifest"] == checksum
                    and rejection["arm"] == stage,
                    "Wrong rejection",
                )
                if name == "nano":
                    announce(stage, marker)
            return status
        outcome = dict(
            status=status["status"],
            manifest=checksum,
            target_checks=status["target_checks"],
            mtp=status["mtp"],
        )
        if status["status"] == "stopped":
            stage = status["stage"]
            require(proc.returncode == 1 and stage in FOCUS_MIN, "Fatal Nano failure")
            marker = result / stage / "result.json"
            require(
                marker.exists()
                and read(marker).get("stage") == "rejected"
                and read(marker).get("manifest") == checksum,
                "Unclassified process or device failure",
            )
        else:
            require(
                (proc.returncode, status["status"])
                in ((0, "complete"), (1, "incomplete"), (0, "diagnostic")),
                "Unexpected Nano exit",
            )
            stage = next(
                (
                    s
                    for s in ("mtp-1", "mtp-2")
                    if (result / s / "result.json").exists()
                    and read(result / s / "result.json")["stage"] == "rejected"
                ),
                None,
            )
        if stage and name == "nano":
            marker = result / stage / "result.json"
            rejection = read(marker)
            require(
                rejection.get("arm") == stage and rejection.get("manifest") == checksum, "Wrong rejection"
            )
            announce(stage, marker)
            outcome["repair"] = stage
        return outcome

    def release():
        return accept(root, base, args.sha256)

    if campaign:
        state = campaign_queue(root, launch, release, left, campaign, fallback)
    else:
        state = coordinate(root, launch, release, left)
    print(json.dumps(state, indent=2))
    return 0 if state["status"] in ("complete", "screened") else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    session = sub.add_parser("approved-session")
    for key in ("nano", "mini", "kit"):
        session.add_argument(key, type=Path)
    session.add_argument("sha256")
    session.add_argument("evidence", type=Path)
    session.add_argument("run_id")
    session.add_argument("stop_epoch", type=int)
    session.add_argument(
        "--campaign",
        choices=[
            "screen-all",
            *(
                f"{level}-{mode}"
                for level in ("screen", "qualify")
                for mode in ("graph", "prefill", "combined", "conv", "rms", "wave", "softmax", "stack")
            ),
        ],
    )
    session.add_argument("--mini-boundaries", action="store_true")
    fix = sub.add_parser("approve-fix")
    fix.add_argument("root", type=Path)
    fix.add_argument("sha256")
    fix.add_argument("request_sha256")
    fix.add_argument("--cpu-passed", action="store_true", required=True)
    args = parser.parse_args()
    if args.action == "approve-fix":
        approve(args.root, args.sha256, args.request_sha256, args.cpu_passed)
        return 0
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
