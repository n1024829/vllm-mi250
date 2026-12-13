import contextlib
import datetime as dt
import os
import platform
import shutil
import signal
import socket
import secrets
import subprocess
import sys
import time
from pathlib import Path

from .io import append, atomic, read, retry_sharing_violation, rows, save, save_rows, sha
from .models import ROOT, checkpoint_check, checkpoint_identity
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
                      ("driver", ["amd-smi", "version", "--json"]),
                      ("fabric", ["amd-smi", "static", "--json"]),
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
        if not simulated and config.get("mini_checkpoint"):
            checkpoint = config["mini_checkpoint"]
            try:
                identity = checkpoint_identity(checkpoint)
                errors = checkpoint_check(checkpoint, hash_weights=True)
                if errors or identity != checkpoint_identity(checkpoint):
                    raise ValueError("Snapshot changed or failed verification " + ", ".join(errors[:5]))
                config["checkpoint_identity"] = identity
            except (OSError, ValueError) as exc:
                config["checkpoint_identity"] = None
                save(run / "checkpoint-blocked.json", {"verdict": "blocked", "error": str(exc)})
        if config.get("sample_directory"):
            from .sample_checks import prefixes
            try:
                evidence = list(prefixes(config["sample_directory"], config["sample_cap_bytes"]))
                save(run / "official-prefix-checks.json", evidence)
                config["sample_verified"] = True
            except (OSError, ValueError, KeyError) as exc:
                config["sample_verified"] = False
                save(run / "sample-blocked.json", {"verdict": "blocked", "error": str(exc)})
        jobs = make_queue(config, simulated, rehearsal, env["host"])
        if shutil.which("git"):
            diff = subprocess.run(["git", "diff", "--no-ext-diff", "HEAD", "--", "cdna2", "tests", "scripts"], cwd=ROOT, check=False, timeout=20,
                                  text=True, encoding="utf-8", errors="replace", stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            if diff.returncode == 0:
                (run / "changes.patch").write_text(diff.stdout, encoding="utf-8")
        save(run / "environment.json", env)
        save(run / "runtime.lock.json", runtime())
        save_rows(run / "queue.jsonl", jobs)
        save(saved, {"schema_version": 1, "config": config, "simulated": simulated, "code": code_hash(),
                     "queue_sha256": sha(run / "queue.jsonl"), "created": stamp(),
                     "working_deadline": stop - reserve, "stop": stop, "owner": secrets.token_hex(12)})
        if not simulated:
            atomic(run / "manifest.sha256", sha(saved) + "\n")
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
            try:
                record = read(status)
            except (ValueError, OSError):
                return None
            if record.get("verdict") in TERMINAL or record.get("verdict") == "transient":
                hashes = record.get("hashes", {})
                if hashes and "config.json" in hashes and all(not Path(name).is_absolute() and ".." not in Path(name).parts
                       and not (attempt / name).is_symlink() and (attempt / name).is_file() and sha(attempt / name) == expected
                       for name, expected in hashes.items()):
                    return attempt, record
            return None  # Never resurrect an older success after corruption.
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
    if trial["kind"] == "collective" or trial.get("tp") == 2:
        from .plan import transport
        value = transport(config)
        if value != transport(trial) or (value is not None and os.getenv("NCCL_P2P_DISABLE") not in (None, str(value))):
            raise ValueError("Conflicting NCCL_P2P_DISABLE settings")
        if value is not None:
            args += ["-e", f"NCCL_P2P_DISABLE={value}"]
        args += ["-e", "NCCL_DEBUG=INFO"]
    if trial["runtime"] == "plugin":
        site = plugin_site(config)
        if site_hash(site) != config.get("plugin_hash") or code_hash(site) != code_hash():
            raise ValueError("Plugin files changed or differ from the controller. Restage and replan.")
        args += ["--mount", f"type=bind,src={site},dst=/opt/cdna2,readonly",
                 "-e", "PYTHONPATH=/opt/cdna2", "-e", "VLLM_PLUGINS=cdna2",
                 "-e", "CDNA2_INKLING=1", "-e", "VLLM_ROCM_USE_AITER=0"]
    else:
        args += ["--mount", f"type=bind,src={ROOT / 'cdna2'},dst=/workspace/cdna2,readonly"]
    if trial["kind"] == "in_process":
        args += ["-e", "VLLM_ENABLE_V1_MULTIPROCESSING=0"]
    if trial["kind"] in {"mini", "profile", "diagnostic", "in_process"} or trial.get("gate") == "t3":
        if not config.get("mini_checkpoint"):
            raise ValueError("Mini checkpoint path is missing")
        model = Path(config["mini_checkpoint"])
        if not config.get("checkpoint_identity") or checkpoint_identity(model) != config["checkpoint_identity"]:
            raise ValueError("Mini failed planning-time verification or changed. Verify the snapshot and replan.")
        missing = checkpoint_check(model)
        if missing:
            raise ValueError("Mini checkpoint missing or mismatched: " + ", ".join(missing[:5]))
        args += ["--mount", f"type=bind,src={model.resolve()},dst=/model,readonly",
                 "-e", "INKLING2_MINI_CHECKPOINT=/model"]
    if trial["kind"] == "prefix":
        samples = Path(config["sample_directory"]).resolve()
        args += ["--mount", f"type=bind,src={samples},dst=/samples,readonly"]
    if trial["kind"] == "mini" and config.get("reference_scores"):
        oracle = Path(config["reference_scores"])
        if not oracle.is_file() or sha(oracle) != config["reference_sha256"]:
            raise ValueError("Configured reference scores are missing or changed")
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


def cleanup_container(name, label, verify=False):
    if not shutil.which("docker"):
        return
    try:
        inspected = subprocess.run(
            ["docker", "inspect", "--format", '{{index .Config.Labels "cdna2.owner"}}', name],
            capture_output=True, text=True, timeout=8)
        if inspected.returncode == 0 and inspected.stdout.strip() == label.split("=", 1)[1]:
            subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=10, check=verify)
        elif verify and (inspected.returncode == 0 or "No such" not in inspected.stderr):
            raise ValueError("Cannot confirm ownership or absence of previous container")
    except (OSError, subprocess.TimeoutExpired):
        if verify:
            raise ValueError("Cannot verify cleanup of previous container") from None


def available(trial, config, simulated, run):
    if "after_oom" in trial:
        prior = completed(run, rows(run / "queue.jsonl")[trial["after_oom"]])
        if not prior or prior[1]["verdict"] != "oom":
            return "skipped", "No OOM on the original workload"
    if trial["kind"] == "prefix" and not config.get("sample_verified"):
        return "blocked", "Official sample pack unavailable or failed verification"
    if trial.get("tp", 1) > len(trial["gpu_ids"]):
        return "unsupported", "Only one selected GPU"
    if trial.get("when") == "mini_isolation_failed":
        for earlier in rows(run / "queue.jsonl")[:trial["order"]]:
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
    if not simulated and trial.get("tp") == 2:
        comms = next((t for t in rows(run / "queue.jsonl") if t["kind"] == "collective"), None)
        result = completed(run, comms) if comms else None
        if (not result or result[1]["verdict"] != "pass"
                or comms.get("nccl_p2p_disable") != trial.get("nccl_p2p_disable")
                or comms.get("gpu_ids") != trial.get("gpu_ids")):
            return "blocked", "Two-rank RCCL smoke did not pass on matching devices and transport"
    if not simulated and trial["runtime"] == "plugin" and trial["kind"] != "plugin":
        jobs = rows(run / "queue.jsonl")
        probe = completed(run, next(t for t in jobs if t["kind"] == "plugin"))
        if not probe or probe[1]["verdict"] != "pass":
            return "blocked", "Plugin registration and kernel smoke must pass before Mini"
        if trial["kind"] == "experts":
            return None  # Packed Small projections do not load the Mini checkpoint.
        if trial.get("mode") != "eager" or trial.get("prefix_cache") or trial["tp"] != 1:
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


def fits(manifest, trial, now=None):
    # Includes the full timeout and a separate allowance for TERM/KILL and Docker cleanup.
    remaining = manifest["working_deadline"] - (time.time() if now is None else now)
    return remaining >= trial["timeout"] + (0.5 if manifest["simulated"] else 30)


def reconcile(run, manifest, owner):
    jobs = {job["id"] for job in rows(run / "queue.jsonl")}
    if (owner["trial"] not in jobs or not str(owner["attempt"]).isdecimal()
            or owner.get("owner") != manifest["owner"] or owner["simulated"] != manifest["simulated"]):
        raise ValueError("Foreign or invalid active process record")
    attempt = run / "trials" / owner["trial"] / str(owner["attempt"])
    if manifest["simulated"]:
        (attempt / "cancel").touch()
        for _ in range(50):
            try:
                with lock(attempt / "worker.lock"):
                    return
            except ValueError:
                time.sleep(.1)
        raise ValueError("Previous simulation did not release its worker lock")
    name = f"cdna2-{owner['trial']}-{owner['attempt']}"
    label = f"cdna2.owner={manifest['owner']}-{owner['trial']}-{owner['attempt']}"
    if (owner["name"], owner["label"]) != (name, label):
        raise ValueError("Refusing to stop a different container")
    cleanup_container(name, label, verify=True)


def storage_available(run, config):
    limit = config.get("storage_cap_bytes")
    if not limit:
        return True
    used = sum(p.stat().st_size for p in run.rglob("*") if p.is_file() and not p.is_symlink())
    return used < limit and shutil.disk_usage(run).free > min(limit - used, 64 << 20)


def deliver(run, manifest, final=False):
    """Charge the transfer before copying. Retain capacity for the final archive."""
    import tempfile
    from .report import export, verify_export

    config = manifest["config"]
    target = Path(config["export_directory"]) / run.name / "latest.zip"
    if manifest["simulated"]:
        return export(run, target)
    remaining = config["transfer_cap_bytes"] - config["sample_cap_bytes"]
    for event in rows(run / "events.jsonl"):
        if event["event"] == "export_reserved":
            remaining -= event["bytes"]
    with tempfile.TemporaryDirectory(dir=run.parent) as temp:
        source = export(run, Path(temp) / "latest.zip")
        sidecar = source.with_suffix(".zip.sha256")
        amount = source.stat().st_size + sidecar.stat().st_size
        if amount > remaining:
            raise ValueError("Export transfer cap exhausted. Raw data retained locally")
        if not final and (amount * 3 > remaining or time.time() >= manifest["working_deadline"]):
            return None
        if time.time() >= manifest["stop"]:
            raise ValueError("Export deadline reached before transfer")
        append(run / "events.jsonl", {"utc": stamp(), "event": "export_reserved", "bytes": amount})
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as staging:
            copied = Path(staging) / source.name
            for original in (source, sidecar):
                with original.open("rb") as reader, (Path(staging) / original.name).open("wb") as writer:
                    while chunk := reader.read(1 << 20):
                        if time.time() >= manifest["stop"]:
                            raise ValueError("Export deadline reached during transfer")
                        writer.write(chunk)
            verify_export(copied)
            os.replace(copied, target)
            os.replace(copied.with_suffix(".zip.sha256"), target.with_suffix(".zip.sha256"))
        verify_export(target)
    return target


def run_attempt(run, manifest, trial, directory, name, label):
    directory.mkdir(parents=True)
    (directory / "logs").mkdir()
    save(directory / "config.json", dict(trial, attempt=int(directory.name)))
    config = manifest["config"]
    skipped = available(trial, config, manifest["simulated"], run)
    if skipped:
        return {"verdict": skipped[0], "error": skipped[1]}
    if not storage_available(run, config):
        return {"verdict": "budget", "error": "Campaign storage limit or disk headroom"}
    if not fits(manifest, trial):
        return {"verdict": "budget", "error": "Timeout and cleanup do not fit before export cutoff"}
    if manifest["simulated"]:
        command = [sys.executable, "-m", "cdna2.worker", str(directory / "config.json"), str(directory)]
    else:
        try:
            command = docker_args(trial, config, directory, name, label)
        except (ValueError, OSError, subprocess.SubprocessError) as error:
            return {"verdict": "blocked", "error": str(error)}
    if not fits(manifest, trial):
        return {"verdict": "budget", "error": "Insufficient time after preflight"}
    save(directory / "command.json", command)
    save(run / "active.json", {"name": name, "label": label, "owner": manifest["owner"], "simulated": manifest["simulated"],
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
                    if not storage_available(run, config):
                        stop_process(process)
                        return {"verdict": "budget", "error": "Campaign storage limit reached"}
                    append(directory / "telemetry.jsonl", {"utc": stamp(), **snapshot()})
                    next_sample = now + 10
                if now >= until or time.time() >= manifest["working_deadline"]:
                    if manifest["simulated"]:
                        (directory / "cancel").touch()
                        with contextlib.suppress(subprocess.TimeoutExpired):
                            process.wait(timeout=.3)
                    stop_process(process)
                    return {"verdict": "timeout", "error": "Trial or campaign deadline reached"}
                time.sleep(min(0.25 if manifest["simulated"] else 2, max(0, until - now)))
        finally:
            stop_process(process)
            if not manifest["simulated"]:
                cleanup_container(name, label)
            retry_sharing_violation((run / "active.json").unlink, True)
    if trial["kind"] in {"mini", "profile"}:
        for log in directory.glob("engine-*/logs/server.log"):
            with log.open("rb") as stream:
                stream.seek(max(0, log.stat().st_size - 65536))
                if b"out of memory" in stream.read().lower():
                    return {"verdict": "oom", "error": "Server reported out of memory"}
    if (directory / "result.json").exists() and process.returncode == 0:
        try:
            result = read(directory / "result.json")
            if result.get("verdict") in TERMINAL | {"transient"}:
                return result
        except (AttributeError, ValueError):
            pass
        return {"verdict": "crash", "error": "Malformed worker result"}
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
    from .report import analyse

    run = run.resolve()
    manifest = read(run / "manifest.json")
    if not manifest["simulated"] and sha(run / "manifest.json") != (run / "manifest.sha256").read_text().strip():
        raise ValueError("Campaign configuration or deadline changed")
    if manifest["code"] != code_hash() or manifest["queue_sha256"] != sha(run / "queue.jsonl"):
        raise ValueError("Campaign inputs changed. Start a new campaign for new code or workloads")
    config = manifest["config"]
    checked_config(config, manifest["simulated"])
    with contextlib.ExitStack() as stack:
        stack.enter_context(lock(run / "supervisor.lock"))
        if not manifest["simulated"]:
            for gpu in sorted(config["gpu_ids"]):
                stack.enter_context(lock(Path.home() / ".cache/cdna2" / f"rocr-gpu-{gpu}.lock"))
        save(run / "supervisor.json", {"pid": os.getpid(), "utc": stamp(), "submission": os.getenv("CDNA2_SUBMISSION")})
        (run / "finished.json").unlink(missing_ok=True)
        active = run / "active.json"
        if active.exists():
            prior = read(active)
            reconcile(run, manifest, prior)
            append(run / "events.jsonl", {"utc": stamp(), "event": "interrupted",
                                         "trial": prior["trial"], "attempt": prior["attempt"]})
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
                label = f"cdna2.owner={manifest['owner']}-{trial['id']}-{number}"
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
                                    for file in directory.rglob("*") if file.is_file() and not file.is_symlink()
                                    and not file.name.startswith(".") and file.suffix != ".lock"}
                save(directory / "status.json", result)
                append(run / "events.jsonl", {"utc": stamp(), "event": result["verdict"],
                                             "trial": trial["id"], "attempt": number})
                analyse(run)
                if config.get("export_directory") and time.time() < manifest["stop"]:
                    try:
                        deliver(run, manifest)
                    except (OSError, ValueError) as error:
                        append(run / "events.jsonl", {"utc": stamp(), "event": "export_failed",
                                                     "reason": str(error)})
                if result["verdict"] != "transient":
                    break
        analyse(run)
        finish = {"utc": stamp(), "provider_auto_stop": config.get("provider_auto_stop")}
        if config.get("export_directory"):
            try:
                if time.time() >= manifest["stop"]:
                    raise ValueError("Export deadline passed. Export offline from the retained run.")
                save(run / "queue-complete.json", finish)
                target = deliver(run, manifest, final=True)
                finish["archive_sha256"] = sha(target)
            except (OSError, ValueError) as error:
                append(run / "events.jsonl", {"utc": stamp(), "event": "export_failed", "reason": str(error)})
                save(run / "export-failed.json", {"utc": stamp(), "reason": str(error)})
                raise
            (run / "export-failed.json").unlink(missing_ok=True)
        save(run / "finished.json", finish)


def watchdog(run):
    manifest = read(run / "manifest.json")
    with lock(run / "watchdog.lock"):
        save(run / "watchdog-ready.json", {"pid": os.getpid(), "utc": stamp(), "submission": os.getenv("CDNA2_SUBMISSION")})
        while not (run / "finished.json").exists() and time.time() < manifest["working_deadline"]:
            time.sleep(min(1, max(0, manifest["working_deadline"] - time.time())))
        active = run / "active.json"
        if active.exists() and not (run / "finished.json").exists():
            owner = read(active)
            reconcile(run, manifest, owner)
    save(run / "watchdog.json", {"utc": stamp()})
