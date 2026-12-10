import contextlib
import datetime as dt
import os
import platform
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

from .io import append, read, rows, save, save_rows, sha
from .models import ROOT, checkpoint_check
from .plan import checked_config, code_hash, make_queue, utc
from .runtime import plugin_site, runtime, site_hash
from .telemetry import snapshot

TERMINAL = {"pass", "failed", "unsupported", "blocked", "oom", "crash", "timeout",
            "provisional", "diagnostic", "budget", "skipped"}


def stamp():
    return dt.datetime.now(dt.timezone.utc).isoformat()


@contextlib.contextmanager
def lock(path):
    """Use OS-owned locks so an interrupted supervisor cannot leave a stale lock."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        if path.stat().st_size == 0:
            handle.write(b"0")
        handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                raise ValueError(f"Already active: {path.name}") from None
        else:
            import fcntl
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError(f"Already active: {path.name}") from None
        yield


def environment():
    result = {"host": socket.gethostname(), "platform": platform.platform(),
              "python": platform.python_version(), "cpu_threads": os.cpu_count(),
              "disk_free_bytes": shutil.disk_usage(ROOT).free, "collected_utc": stamp()}
    for name in ("git", "docker", "rocminfo", "amd-smi", "rocm-smi", "ssh", "rocprofv3"):
        result[name] = shutil.which(name)
    for key, argv in (("git_head", ["git", "rev-parse", "HEAD"]),
                      ("git_status", ["git", "status", "--short"]),
                      ("topology", ["amd-smi", "topology", "--json"])):
        try:
            done = subprocess.run(argv, cwd=ROOT, text=True, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, timeout=8, check=False)
            if done.returncode == 0:
                result[key] = done.stdout.strip()[:25000]
        except (OSError, subprocess.TimeoutExpired):
            continue
    return result


def initialise(run, config, simulated=False, rehearsal=False):
    run.mkdir(parents=True, exist_ok=True)
    config = checked_config(config, simulated)
    with lock(run / "plan.lock"):
        saved = run / "manifest.json"
        if saved.exists():
            raise ValueError("Campaign already exists. Use status, resume or a new run directory")
        now = time.time()
        stop = utc(config["stop_utc"])
        if now >= stop:
            raise ValueError("Campaign deadline already passed")
        reserve = config["reserve_seconds"] if simulated else max(config["reserve_seconds"], (stop - now) * 0.10)
        if now + reserve >= stop:
            raise ValueError("No execution time remains after reserving export time")
        if not simulated and Path(config["export_directory"]).resolve().is_relative_to(run.resolve()):
            raise ValueError("Export destination must be outside the campaign directory")
        env = environment()
        jobs = make_queue(config, simulated, rehearsal, env["host"])
        if config.get("sample_directory"):
            from .sample_checks import prefixes
            evidence = list(prefixes(config["sample_directory"], config["sample_cap_bytes"]))
            save(run / "official-prefix-checks.json", evidence)
        if shutil.which("git"):
            diff = subprocess.run(["git", "diff", "--binary", "HEAD"], cwd=ROOT, check=False, timeout=20,
                                  text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            if diff.returncode == 0:
                (run / "changes.patch").write_text(diff.stdout, encoding="utf-8")
        save(run / "environment.json", env)
        save(run / "runtime.lock.json", runtime())
        save_rows(run / "queue.jsonl", jobs)
        save(saved, {"schema_version": 1, "config": config, "simulated": simulated, "code": code_hash(),
                     "queue_sha256": sha(run / "queue.jsonl"), "created": stamp(),
                     "working_deadline": stop - reserve, "stop": stop})
        return jobs


def attempts(run, trial):
    data = run / "trials" / trial["id"]
    if not data.exists():
        return []
    return sorted((p for p in data.iterdir() if p.is_dir() and p.name.isdigit()),
                  key=lambda p: int(p.name))


def completed(run, trial):
    for attempt in reversed(attempts(run, trial)):
        status = attempt / "status.json"
        if status.exists():
            record = read(status)
            if record["verdict"] in TERMINAL or record["verdict"] == "transient":
                hashes = record.get("hashes", {})
                if all((attempt / name).is_file() and sha(attempt / name) == expected
                       for name, expected in hashes.items()):
                    return attempt, record
    return None


def image_for(trial, config):
    if trial["runtime"] == "legacy":
        image = config.get("inkling_image_id")
    elif trial["runtime"] in {"stock", "plugin"}:
        image = runtime()["stock_image"]
    else:
        raise ValueError("Unknown trial runtime")
    if trial["image"] != image:
        raise ValueError("Trial image does not match its runtime pin")
    return image


def docker_args(trial, config, path, name, label):
    if os.name != "posix":
        raise ValueError("Run real hardware trials on Linux")
    image = image_for(trial, config)
    if not image:
        raise ValueError("Pinned Inkling image ID has not been staged")
    check = subprocess.run(["docker", "image", "inspect", image], capture_output=True, timeout=15)
    if check.returncode:
        raise ValueError("Pinned image is absent. Stage it before the rental")
    args = ["docker", "run", "--rm", "--pull", "never", "--name", name, "--label", label,
            "--network", "none", "--device", "/dev/kfd", "--device", "/dev/dri", "--shm-size", "8g",
            "--ulimit", "memlock=-1", "--cap-add", "IPC_LOCK",
            "-e", "ROCR_VISIBLE_DEVICES=" + ",".join(map(str, trial["gpu_ids"])),
            "-e", "HF_HUB_OFFLINE=1", "-e", "VLLM_NO_USAGE_STATS=1", "-e", "VLLM_USE_RUST_FRONTEND=0",
            "--mount", f"type=bind,src={path.resolve()},dst=/trial"]
    if trial["runtime"] == "plugin":
        site = plugin_site(config)
        if site_hash(site) != config.get("plugin_hash") or code_hash(site) != code_hash():
            raise ValueError("Plugin files changed or differ from the controller. Restage and replan.")
        args += ["--mount", f"type=bind,src={site},dst=/opt/cdna2,readonly",
                 "-e", "PYTHONPATH=/opt/cdna2", "-e", "VLLM_PLUGINS=cdna2",
                 "-e", "CDNA2_INKLING=1", "-e", "VLLM_ROCM_USE_AITER=0"]
    else:
        args += ["--mount", f"type=bind,src={ROOT / 'cdna2'},dst=/workspace/cdna2,readonly"]
    if trial["kind"] in {"mini", "profile", "diagnostic"} or trial.get("gate") == "t3":
        if not config.get("mini_checkpoint"):
            raise ValueError("Mini checkpoint path is missing")
        model = Path(config["mini_checkpoint"])
        missing = checkpoint_check(model)
        if missing:
            raise ValueError("Mini checkpoint missing or mismatched: " + ", ".join(missing[:5]))
        args += ["--mount", f"type=bind,src={model.resolve()},dst=/model,readonly",
                 "-e", "INKLING2_MINI_CHECKPOINT=/model"]
    if trial["kind"] == "mini" and config.get("reference_scores"):
        oracle = Path(config["reference_scores"])
        if not oracle.is_file():
            raise ValueError("Configured reference scores are absent")
        args += ["--mount", f"type=bind,src={oracle.resolve()},dst=/oracle.json,readonly"]
    if trial["kind"] == "gate":
        entry = "bash"
        payload = ["/tests/t2-gfx90a.sh"]
        if trial["gate"] == "t3":
            args += ["-e", f"GPU_COUNT={trial['tp']}", "-e", "RUN_FULL_VALIDATION=1"]
            payload = ["/tests/t3-serve-smoke.sh"]
    elif trial["kind"] == "diagnostic":
        source = config.get("inkling_source")
        if not source:
            raise ValueError("The diagnostics require the pinned Inkling source checkout")
        path_in_source = runtime()["inkling_tree"] + "/tests/qualification/diag_batch_isolation_tp1.py"
        if not (Path(source) / path_in_source).is_file():
            raise ValueError("Pinned Inkling diagnostic script is absent")
        revision = subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True,
                                           timeout=10).strip()
        if revision != runtime()["inkling_revision"]:
            raise ValueError("Inkling diagnostic checkout does not match the lock")
        args += ["--mount", f"type=bind,src={Path(source).resolve()},dst=/inkling-source,readonly"]
        entry = "python3"
        payload = [f"/inkling-source/{path_in_source}", "--arms", trial["arm"]]
        args += ["-w", "/trial"]
    else:
        args += ["-w", "/workspace"]
        entry = "python3"
        payload = ["-m", "cdna2.worker", "/trial/config.json", "/trial"]
    return args + ["--entrypoint", entry, image] + payload


def cleanup_container(name, label):
    if not shutil.which("docker"):
        return
    try:
        inspected = subprocess.run(
            ["docker", "inspect", "--format", '{{index .Config.Labels "cdna2.owner"}}', name],
            capture_output=True, text=True, timeout=8)
        if inspected.returncode == 0 and inspected.stdout.strip() == label.split("=", 1)[1]:
            subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return


def available(trial, config, simulated, run):
    if trial.get("tp", 1) > len(trial["gpu_ids"]):
        return "unsupported", "Only one selected GPU"
    if trial.get("when") == "mini_isolation_failed":
        for earlier in rows(run / "queue.jsonl"):
            result = completed(run, earlier)
            if earlier.get("runtime") == trial["runtime"] and result and result[1].get("isolation_failed"):
                break
        else:
            return "skipped", "No Mini isolation failure recorded"
    if not simulated and trial["kind"] != "device":
        device = rows(run / "queue.jsonl")[0]
        probe = completed(run, device)
        if not probe or probe[1]["verdict"] != "pass":
            return "blocked", "Selected gfx90a devices did not pass the preflight"
    if not simulated and trial["runtime"] == "plugin" and trial["kind"] != "plugin":
        jobs = rows(run / "queue.jsonl")
        probe = completed(run, next(t for t in jobs if t["kind"] == "plugin"))
        if not probe or probe[1]["verdict"] != "pass":
            return "blocked", "Plugin registration and kernel smoke must pass before Mini"
        if trial.get("mode") != "eager" or trial["tp"] != 1:
            eager = next(t for t in jobs if t["runtime"] == "plugin" and t.get("mode") == "eager"
                         and t["tp"] == 1)
            result = completed(run, eager)
            if not result or result[1]["verdict"] not in {"pass", "provisional"}:
                return "blocked", "Plugin Mini TP1 eager checks must succeed first"
    if not simulated and trial["runtime"] == "legacy" and trial.get("tp") == 2:
        if not any((outcome := completed(run, item)) and outcome[1]["verdict"] == "pass"
                   for item in rows(run / "queue.jsonl") if item.get("gate") == "t3" and item.get("tp") == 1):
            return "blocked", "Mini TP1 gate must pass before the TP2 gate"
    return None


def stop_process(process):
    if process.poll() is not None:
        return
    if os.name == "posix":
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
    else:
        process.terminate()
    try:
        process.wait(timeout=4)
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
        process.wait()


def run_attempt(run, manifest, trial, directory, name, label):
    directory.mkdir(parents=True)
    (directory / "logs").mkdir()
    save(directory / "config.json", trial)
    config = manifest["config"]
    skipped = available(trial, config, manifest["simulated"], run)
    if skipped:
        return {"verdict": skipped[0], "error": skipped[1]}
    remaining = manifest["working_deadline"] - time.time()
    if remaining < (0.1 if manifest["simulated"] else 30):
        return {"verdict": "budget", "error": "Export cutoff reached"}
    if manifest["simulated"]:
        command = [sys.executable, "-m", "cdna2.worker", str(directory / "config.json"), str(directory)]
    else:
        try:
            command = docker_args(trial, config, directory, name, label)
        except (ValueError, OSError, subprocess.SubprocessError) as error:
            return {"verdict": "blocked", "error": str(error)}
    save(directory / "command.json", command)
    save(run / "active.json", {"name": name, "label": label, "simulated": manifest["simulated"],
                              "trial": trial["id"], "attempt": directory.name})
    timeout = min(trial["timeout"], max(0, manifest["working_deadline"] - time.time()))
    with (directory / "logs/worker.log").open("wb") as handle:
        process = subprocess.Popen(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, start_new_session=os.name == "posix")
        try:
            until = time.monotonic() + timeout
            next_sample = 0
            while process.poll() is None:
                now = time.monotonic()
                save(run / "heartbeat.json", {"utc": stamp(), "trial": trial["id"]})
                if not manifest["simulated"] and now >= next_sample:
                    append(directory / "telemetry.jsonl", {"utc": stamp(), **snapshot()})
                    next_sample = now + 10
                if now >= until or time.time() >= manifest["working_deadline"]:
                    stop_process(process)
                    return {"verdict": "timeout", "error": "Trial or campaign deadline reached"}
                time.sleep(min(0.25 if manifest["simulated"] else 2, max(0, until - now)))
        finally:
            stop_process(process)
            if not manifest["simulated"]:
                cleanup_container(name, label)
            (run / "active.json").unlink(missing_ok=True)
    if (directory / "result.json").exists():
        return read(directory / "result.json")
    if trial["kind"] in {"gate", "diagnostic"}:
        log = (directory / "logs/worker.log").read_text(encoding="utf-8", errors="replace")
        if process.returncode == 77 or (process.returncode == 0 and "SKIP:" in log and "passed" not in log.lower()):
            return {"verdict": "unsupported", "error": "Upstream gate skipped"}
        if process.returncode:
            return {"verdict": "failed", "error": f"Exit {process.returncode}",
                    "isolation_failed": "_batch_isolation" in log}
        return {"verdict": "diagnostic" if trial["kind"] == "diagnostic" else "pass",
                "coverage": "pinned upstream script exit status"}
    return {"verdict": "crash", "error": f"worker exited {process.returncode} without results"}


def run_campaign(run):
    from .report import analyse, export

    run = run.resolve()
    manifest = read(run / "manifest.json")
    if manifest["code"] != code_hash() or manifest["queue_sha256"] != sha(run / "queue.jsonl"):
        raise ValueError("Campaign inputs changed. Start a new campaign for new code or workloads")
    config = manifest["config"]
    checked_config(config, manifest["simulated"])
    with contextlib.ExitStack() as stack:
        stack.enter_context(lock(run / "supervisor.lock"))
        if not manifest["simulated"]:
            for gpu in sorted(config["gpu_ids"]):
                stack.enter_context(lock(Path.home() / ".cache/cdna2" / f"rocr-gpu-{gpu}.lock"))
        active = run / "active.json"
        if active.exists():
            prior = read(active)
            if not prior["simulated"]:
                cleanup_container(prior["name"], prior["label"])
            active.unlink()
        for trial in rows(run / "queue.jsonl"):
            result = completed(run, trial)
            if result and (result[1]["verdict"] != "transient"
                           or int(result[0].name) > config["max_retries"]):
                continue
            tries = 2 if result is None and config["max_retries"] else 1
            for _ in range(tries):
                number = max((int(p.name) for p in attempts(run, trial)), default=0) + 1
                directory = run / "trials" / trial["id"] / str(number)
                name = f"cdna2-{trial['id']}-{number}"
                label = f"cdna2.owner={trial['id']}-{number}"
                append(run / "events.jsonl", {"utc": stamp(), "event": "started",
                                             "trial": trial["id"], "attempt": number})
                started = time.monotonic()
                try:
                    result = run_attempt(run, manifest, trial, directory, name, label)
                except (OSError, subprocess.SubprocessError) as error:
                    result = {"verdict": "transient", "error": str(error)}
                    if not manifest["simulated"]:
                        cleanup_container(name, label)
                    active.unlink(missing_ok=True)
                result.update({"seconds": time.monotonic() - started, "utc": stamp(), "schema_version": 1})
                result["hashes"] = {file.relative_to(directory).as_posix(): sha(file)
                                    for file in directory.rglob("*") if file.is_file()}
                save(directory / "status.json", result)
                append(run / "events.jsonl", {"utc": stamp(), "event": result["verdict"],
                                             "trial": trial["id"], "attempt": number})
                analyse(run)
                if config.get("export_directory") and time.time() < manifest["stop"]:
                    try:
                        export(run, Path(config["export_directory"]) / run.name / "latest.zip")
                    except (OSError, ValueError) as error:
                        append(run / "events.jsonl", {"utc": stamp(), "event": "export_failed",
                                                     "reason": str(error)})
                if result["verdict"] != "transient":
                    break
        save(run / "finished.json", {"utc": stamp(), "provider_auto_stop": config.get("provider_auto_stop")})
        analyse(run)
        if config.get("export_directory") and time.time() < manifest["stop"]:
            export(run, Path(config["export_directory"]) / run.name / "latest.zip")


def watchdog(run):
    manifest = read(run / "manifest.json")
    with lock(run / "watchdog.lock"):
        while not (run / "finished.json").exists() and time.time() < manifest["working_deadline"]:
            time.sleep(min(5, max(0, manifest["working_deadline"] - time.time())))
        active = run / "active.json"
        if active.exists():
            owner = read(active)
            if not owner["simulated"]:
                cleanup_container(owner["name"], owner["label"])
        save(run / "watchdog.json", {"utc": stamp()})
