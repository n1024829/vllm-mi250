"""Sequential guest supervisor. No provider actions or automatic launch. Test mode cannot run a plan command."""

import fcntl
import os
import re
import shutil
import signal
import socket
import stat
import subprocess
import sys
import time
from pathlib import Path

from exporter import pack
from gates import MTP, PLAN, PLAN_SHA, SITE, R, S, check, need, read, rows, sha

from cdna2 import dspark, telemetry
from cdna2.io import append, save

G = 2**30
DOCKER = "/usr/bin/docker"
BUDGET = [600, 480, 600, 600, 1800, 900, 300, 900, 300, 900, 300, 1200, 2100, 2100, 1200, 2100, 2100]
JOBS = {j["name"]: dict(j, seconds=t) for j, t in zip(PLAN["jobs"], BUDGET, strict=True)}
DRAFT = ("smoke", "eager", "graph")


def local(*args, timeout=15):
    return subprocess.run(args, capture_output=True, check=True, text=True, timeout=timeout).stdout.strip()


def lock(p):
    f = p.open("a")
    try:
        fcntl.flock(f, fcntl.LOCK_NB | fcntl.LOCK_EX)
    except BlockingIOError:
        f.close()
        raise SystemExit(73)
    return f


def protect(run):
    # Metadata only records a provider readback that must be independently checked before deployment.
    cfg = read(run / "limits.private.json")
    proof = read(run / "protection.private.json")
    end = min(cfg["authorised_end"], cfg["project_end"])
    need(
        cfg["work"] == end - 4500
        and cfg["stop"] == end - 1800
        and cfg["fallback"] == end - 1200
        and time.time() < cfg["work"]
        and proof["stop_at"] <= cfg["fallback"]
        and proof["stop_at"] >= cfg["stop"]
        and proof["access_through"] >= proof["stop_at"]
        and proof["limits_sha256"] == sha(run / "limits.private.json")
        and all(
            proof[k] is True
            for k in ("read_back", "graceful", "independent", "single_use", "authorised", "host_preflight")
        )
        and proof["id"] == cfg["id"]
        and proof["name"] == cfg["name"]
        and proof["host"] == cfg["host"] == socket.gethostname().split(".")[0]
        and proof["site"] == SITE
        and proof["plan"] == PLAN_SHA
        and proof["boot"] == Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        and cfg["tag"] == run.name
        and re.fullmatch("mini-[a-f0-9]{16}", run.name)
        and not (run / "halt").exists(),
        "shutdown/host",
    )
    need(0 < cfg["evidence_cap"] <= 8 * G and 0 < cfg["transfer_cap"] <= 8 * G, "caps")
    need(
        cfg["id"]
        and cfg["name"]
        and cfg["authorised_at"] <= proof["verified_at"] <= time.time()
        and 0 <= time.time() - proof["verified_at"] <= cfg["work"] - cfg["authorised_at"]
        and cfg["authorised_at"] <= time.time()
        and proof["readback_id"]
        and proof["archive_sha256"] == cfg["archive_sha256"]
        and re.fullmatch("[0-9a-f]{64}", cfg["archive_sha256"]),
        "proof",
    )
    need(not run.is_relative_to(S) and not S.is_relative_to(run), "separate results")
    need(sha(S / "plan.json") == PLAN_SHA, "drift")
    return cfg


def transfer_usage(run, cap):
    ledger = run / "transfers.jsonl"
    need(ledger.is_file() and not ledger.is_symlink(), "missing transfer ledger")
    entries = rows(ledger)
    need(
        all(
            type(e["bytes"]) is int and e["bytes"] > 0 and e["direction"] in ("in", "out") for e in entries
        ),
        "invalid transfer",
    )
    used = sum(e["bytes"] for e in entries)
    need(used <= cap, "transfer limit")
    return used


def reserve(run, direction, size):
    # Account before each attempt, including retries and sidecars. Never transfer here.
    with lock(run / "transfer.lock"):
        cfg = read(run / "limits.private.json")
        cap = cfg["transfer_cap"]
        need(
            type(cap) is int
            and 0 < cap <= 8 * G
            and direction in ("in", "out")
            and type(size) is int
            and size > 0,
            "transfer",
        )
        need(transfer_usage(run, cap) + size <= cap, "transfer limit")
        append(run / "transfers.jsonl", dict(direction=direction, bytes=size))
        return transfer_usage(run, cap)


def cleanup(tag):
    need(re.fullmatch("mini-[a-f0-9]{16}", tag), "ownership")

    def owned():
        return local(DOCKER, "ps", "-q", "--no-trunc", "--filter", "label=cdna2.parity=" + tag).split()

    ids = owned()
    need(all(re.fullmatch("[0-9a-f]{64}", item) for item in ids), "bad container id")
    if ids:
        local(DOCKER, "stop", "--time", "20", *ids, timeout=40)
    need(not owned(), "owned containers still active")


def watch(run, deadline, sim):
    with lock(run / "watch.lock"):
        while time.time() < deadline and not (run / "halt").exists():
            if (run / "complete").exists():
                return
            if not sim:
                try:
                    need(protect(run)["work"] == deadline, "cutoff")
                except Exception:
                    break
            save(
                run / "watchdog.json",
                dict(state="armed", time=time.time(), deadline=deadline, pid=os.getpid()),
            )
            time.sleep(0.08 if sim else 1)
        (run / "halt").touch()
        save(run / "watchdog.json", dict(state="fired", deadline=deadline, time=time.time()))
        if not sim:
            try:
                local("systemctl", "stop", "--no-block", run.name + "-queue.service")
            finally:
                cleanup(run.name)


def evidence_bytes(run):
    """Account for regular files while Triton and the supervisor publish atomically."""
    used = 0
    for path in run.rglob("*"):
        try:
            entry = path.lstat()
        except FileNotFoundError:
            # Both Triton and cdna2.io.atomic rename temporary files.
            # Keep missing completed evidence and other I/O errors fatal.
            if not path.is_relative_to(run / "cache") and not path.name.startswith(".partial-"):
                raise
            continue
        if stat.S_ISREG(entry.st_mode):
            used += entry.st_size
    return used


def protection(run, deadline, sim):
    w = read(run / "watchdog.json")
    need(
        w["state"] == "armed"
        and w["deadline"] == deadline
        and 0 <= time.time() - w["time"] < 6
        and not (run / "halt").exists(),
        "watchdog",
    )
    os.kill(w["pid"], 0)
    if not sim:
        cfg = protect(run)
        need(cfg["work"] == deadline, "window changed")
        used = evidence_bytes(run)
        need(used + 256 * 2**20 < cfg["evidence_cap"] and shutil.disk_usage(run).free > 21 * G, "storage")
        transfer_usage(run, cfg["transfer_cap"])


def disposition(job, status, now, deadline, margin):
    if any(status.get(n, {}).get("state") != "pass" for n in job["needs"]):
        return "blocked"
    if now + job["seconds"] + margin >= deadline:
        return "refused"
    return "ready"


def environment(run, j):
    cfg = protect(run)
    env = dict(
        HOME=cfg["home"],
        PATH=str(R / "bin") + ":/usr/local/bin:/usr/bin:/bin",
        LANG="C.UTF-8",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=str(S),
        ROCR_VISIBLE_DEVICES="0",
        CDNA2_PLUGIN_SITE=str(S / "staging/mini-parity/site"),
        CDNA2_KERNEL_CACHE=str(run / "cache"),
        CDNA2_RESULTS=str(run / "results"),
        MI_TAG=run.name,
        MI_JOB=j["name"],
        HF_HUB_OFFLINE="1",
    )
    if j["name"] not in ("register", "runtime_cpu", "gpu", "witness", "architecture"):
        env["INKLING2_MINI_CHECKPOINT"] = str(Path(cfg["mini"]).resolve(strict=True))
    if "pytest" in j["argv"]:
        env["CDNA2_TEST_WHEELS"] = cfg["wheels"]
    if j["name"] in DRAFT:
        mtp = Path(cfg["mtp"]).resolve(strict=True)
        need(
            not mtp.is_relative_to(Path(env["INKLING2_MINI_CHECKPOINT"]))
            and dspark.verify_draft(mtp) == MTP,
            "draft",
        )
        env["INKLING2_DSPARK_CHECKPOINT"] = str(mtp)
    return env


def run_job(run, j, limit, sim, log):
    env = {"PATH": "/usr/bin:/bin", "HOME": str(run)} if sim else environment(run, j)
    cmd = j["argv"]
    if sim:
        need(cmd[:2] == [sys.executable, "-c"] and j["name"].startswith("mock-"), "simulation only")
    else:
        need(j == JOBS[j["name"]] and sha(S / "plan.json") == PLAN_SHA, "drift")
        protection(run, limit, False)
        need(time.time() + j["seconds"] + 90 < limit, "insufficient time after preflight")
    with log.open("xb") as output:
        until = time.monotonic() + j["seconds"]
        proc = subprocess.Popen(
            cmd, cwd=S, stdout=output, stderr=subprocess.STDOUT, env=env, start_new_session=True
        )
        try:
            while proc.poll() is None:
                if time.monotonic() >= until:
                    return 124
                if time.time() >= limit or (run / "halt").exists():
                    return 125
                protection(run, limit, sim)
                sample = dict(
                    time=time.time(), job=j["name"], pid=proc.pid, free=shutil.disk_usage(run).free
                )
                if not sim:
                    x = telemetry.snapshot()
                    (gpu,) = x["hbm_devices"]
                    need(
                        63 * G < gpu["total_bytes"] <= 64 * G
                        and 0 < gpu["temperature_millicelsius"] < 90000
                        and x["host_ram_available_bytes"] > 3 * G,
                        "device health",
                    )
                    sample.update(x)
                save(run / "heartbeat.json", sample)
                append(run / "telemetry.jsonl", sample)
                try:
                    proc.wait(timeout=0.04 if sim else 1)
                except subprocess.TimeoutExpired:
                    pass
            return proc.returncode
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=4)
            if not sim:
                cleanup(run.name)


def queue(run, limit, mocks=None):
    sim = mocks is not None
    if not sim:
        need(
            protect(run)["work"] == limit
            and local("timedatectl", "show", "-p", "NTPSynchronized", "--value") == "yes",
            "time",
        )
        need(os.access(R / "bin/docker", os.X_OK) and not run.is_relative_to(S), "deployment")
        import runpy

        runpy.run_path(str(S / "scripts/parity-handoff.py"))["verify"](S)
        from cdna2.models import checkpoint_check

        cfg = protect(run)
        need(not checkpoint_check(Path(cfg["mini"]), hash_weights=True), "Mini SHA")
        protection(run, limit, False)
    with lock(run / "queue.lock"):
        stamp = run / "status.json"
        state = read(stamp) if stamp.exists() else {}
        results = run / "results"
        if not sim:
            need(
                not (run / "complete").exists() and set(state) == set(list(JOBS)[: len(state)]), "stale run"
            )
            if not state:
                need(
                    not any((run / n).exists() for n in ("results", "cache", "logs", "exports")),
                    "fresh locations required",
                )
            # A disconnected client should reattach to the resident queue.
            # Never trust an interrupted or edited status file as an admission ticket.
            need(not state, "inspect prior session instead of relaunching")
        for folder in (results, run / "cache", run / "logs", run / "exports"):
            folder.mkdir(exist_ok=True)
        for j in mocks if sim else JOBS.values():
            name = j["name"]
            if name in state:
                need(state[name]["state"] != "running", "interrupted job requires manual evidence review")
                continue
            protection(run, limit, sim)
            action = disposition(j, state, time.time(), limit, 0.1 if sim else 90)
            if action != "ready":
                state[name] = dict(state=action, requires=j["needs"])
                save(stamp, state)
                continue
            log = run / "logs" / (name + ".log")
            before = set(results.glob("mini-tp1-cache*"))
            state[name] = dict(state="running", start=time.time(), timeout=j["seconds"])
            save(stamp, state)
            if not sim and (name in DRAFT or "decode_profile" in j):
                try:
                    environment(run, j)
                except (KeyError, ValueError, OSError):
                    state[name] = dict(state="blocked", reason="MTP, evidence capacity or protection")
                    save(stamp, state)
                    continue
            if not sim and name == "graph":
                need(sha(results / "eager/result.json") == state["eager"]["report"], "eager changed")
            try:
                rc = run_job(run, j, limit, sim, log)
                if not sim:
                    protection(run, limit, False)
            except Exception as exc:
                state[name].update(state="failed", end=time.time(), receipt_failure=type(exc).__name__)
                save(stamp, state)
                (run / "halt").touch()
                raise
            outcome = "pass" if rc == 0 else ("timeout" if rc == 124 else "failed")
            detail = {}
            if not sim and rc == 0:
                try:
                    detail = check(
                        name,
                        results,
                        set(results.glob("mini-tp1-cache*")) - before,
                        log.read_text(errors="replace"),
                    )
                    if name == "graph":
                        need(
                            sha(results / "eager/result.json") == state["eager"]["report"], "eager mutated"
                        )
                except Exception as e:
                    outcome = "failed"
                    detail = {"receipt_failure": type(e).__name__}
                    (run / "logs" / (name + ".failure")).write_text(repr(e))
            state[name].update(state=outcome, code=rc, end=time.time(), detail=detail, log=sha(log))
            if not sim and name == "eager" and outcome == "pass":
                state[name]["report"] = sha(results / "eager/result.json")
            save(stamp, state)
            if not sim:
                protection(run, limit, False)
                if (
                    name
                    in (
                        "register",
                        "reasoning",
                        "reasoning-zero",
                        "tiles",
                        "architecture",
                        "trace-unsplit-check",
                        "chunked",
                        "model-decode-graph",
                        *DRAFT,
                    )
                    or "decode_profile" in j
                    or "expert_decode" in j
                    or outcome != "pass"
                ):
                    dest = run / "exports" / (name + ".zip")
                    for filename in ("status.json", "heartbeat.json", "watchdog.json", "telemetry.jsonl"):
                        source = run / filename
                        if source.exists():
                            shutil.copyfile(source, results / filename)
                    pack(results, dest)
        if not sim:
            save(results / "status.json", state)
            pack(results, run / "exports/final.zip")
            protection(run, limit, False)
        (run / "complete").touch()
        return state


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "reserve":
        print(reserve(Path(sys.argv[2]).resolve(strict=True), sys.argv[3], int(sys.argv[4])))
        sys.exit()
    action, path = sys.argv[1:]
    run = Path(path).resolve(strict=True)
    cfg = protect(run)
    need(action in ("queue", "watch"), "operation")
    if action == "watch":
        watch(run, cfg["work"], False)
    else:
        queue(run, cfg["work"])
