"""Allowlisted campaign exports. Never include checkpoint payloads or private configuration."""

import re
from pathlib import Path

from vllm_cdna2.io import canonical

PUBLIC = {
    "schema_version",
    "campaign",
    "scope",
    "gpu_ids",
    "stop_utc",
    "reserve_seconds",
    "max_retries",
    "storage_cap_bytes",
    "transfer_cap_bytes",
    "sample_cap_bytes",
    "sample_mode",
    "enable_tp2",
    "provider_auto_stop",
    "profile",
    "nccl_p2p_disable",
    "plugin_hash",
    "sample_verified",
    "reference_sha256",
    "inkling_image_id",
}
ROOT_FILES = {
    "manifest.json",
    "queue.jsonl",
    "events.jsonl",
    "environment.json",
    "changes.patch",
    "runtime.lock.json",
    "queue-complete.json",
    "finished.json",
    "heartbeat.json",
    "watchdog.json",
    "run.log",
    "watchdog.log",
    "official-prefix-checks.json",
    "sample-blocked.json",
    "checkpoint-blocked.json",
}
EVIDENCE = {
    "config.json",
    "status.json",
    "command.json",
    "dispatch.json",
    "server-command.json",
    "startup.json",
    "result.json",
    "requests.jsonl",
    "accuracy.jsonl",
    "telemetry.jsonl",
    "components.jsonl",
    "warmups.jsonl",
    "first-failure.json",
    "worker.log",
    "server.log",
    "worker-0.json",
    "worker-1.json",
    "trace-summary.json",
    "slots.jsonl",
    "profile-requests.jsonl",
    "workload.json",
    "profile.json",
}


def include(path):
    if any(p.startswith(".") for p in path.parts):
        return False
    if len(path.parts) == 1:
        return path.name in ROOT_FILES
    if path.parts[0] == "report":
        return path.name in {
            "summary.md",
            "index.html",
            "trials.csv",
            "comparisons.csv",
            "components.csv",
            "accuracy.csv",
            "requests.csv",
            "next-run.json",
            "failures.json",
            "telemetry.csv",
        }
    return path.parts[0] == "trials" and (
        path.name in EVIDENCE
        or ("traces" in path.parts and path.suffix == ".csv")
        or (
            path.parent.name == "traces"
            and path.name.startswith(("prefill_", "decode_"))
            and path.name.endswith(".pt.trace.json")
        )
    )


def clean(text, config, run):
    paths = {str(run.resolve()), str(Path.home()), str(Path.cwd())}
    paths.update(v for k, v in config.items() if k not in PUBLIC and isinstance(v, str) and len(v) > 2)
    for value in sorted(paths, key=len, reverse=True):
        for token in (canonical(value)[1:-1], value, value.replace("\\", "/")):
            text = text.replace(token, "[private]")
    text = re.sub(r"(?i)(bearer\s+|https?://[^/:\s]+:)[^@\s\"',]+", r"\1[redacted]", text)
    text = re.sub(
        r"(?i)((?:hf_token|api[_-]?key|password|access[_-]?token|secret|authorization)"
        r"[\"']?\s*[:=]\s*[\"']?)(?!bearer\b)[^\"'\s,}]+",
        r"\1[redacted]",
        text,
    )
    return re.sub(r"\b(?:hf_|gh[pousr]_|github_pat_|sk-)[a-zA-Z0-9_-]{8,}", "[redacted]", text)
