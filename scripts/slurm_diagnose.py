"""Classify a private Slurm log locally. Never qualify, retry or publish a result."""

import argparse
import json
import re
from pathlib import Path

RECOVERY = {
    "dependency": "Verify each prerequisite job and its sealed receipt before resubmitting children.",
    "timeout": "Locate the last completed stage and check the allocation and per-worker limits.",
    "interrupted": "Confirm the worker exited and the allocation was released before restarting.",
    "scheduler": "Reconcile job identity and final accounting with the controller before any retry.",
    "host_memory": "Compare MaxRSS and cgroup limits. Reduce concurrent host workers.",
    "device_memory": "Check free HBM, cache reservation and peak scratch on the assigned die.",
    "dependency_missing": "Check the offline wheel inventory and imports in the pinned runtime.",
    "llvm_registry": (
        "Inspect the aborting subprocess and compare loaded LLVM libraries with the pinned runtime. "
        "Check container and host library paths before retrying."
    ),
    "build": "Compare checkout, installed wheel, manifest, offline report and checkpoint with the pins.",
    "device": "Check Slurm assignment, visibility variables and the device count and architecture.",
    "container": "Verify the SIF digest, Apptainer startup and read-only model and tokenizer binds.",
    "capture": "Discard the engine. Check capture support, graph shape and memory headroom.",
    "replay": "Discard the engine. Check graph invalidation, slot ownership and replay counters.",
    "parity": "Stop timing. Preserve private traces and reproduce against a fresh ordered control.",
    "dispatch": "Compare requested flags with actual kernel and graph dispatch counters.",
    "evidence": "Recover the original accounting, log, markers and receipts. Do not infer a pass.",
    "unknown": "Inspect the private launcher and first failing stage before deciding whether to retry.",
}

# Log matches are hints, never a substitute for allocation records or the first traceback.
SIGNALS = {
    "dependency": r"DependencyNeverSatisfied|invalid dependency",
    "timeout": r"TimeoutExpired|TimeoutError|time limit exceeded|due to time limit",
    "interrupted": r"KeyboardInterrupt|InterruptedError|terminated by signal|SIG(?:TERM|KILL)",
    # A memory.events dump includes zero counters too. A positive count is
    # still only a hint: the counter can predate the failed step.
    "host_memory": (
        r"\b[1-9][0-9]*\s+oom[_ -]kill\s+event"
        r"|\boom_(?:group_)?kill\s+[1-9][0-9]*\b"
        r"|\boom-kill:|cannot allocate memory|\bMemoryError:|exceeded.*memory limit"
    ),
    "device_memory": r"(?:HIP|CUDA) (?:error: )?out of memory|hipErrorOutOfMemory|torch\.OutOfMemoryError",
    "dependency_missing": r"ModuleNotFoundError|ImportError:|No matching distribution|command not found",
    "llvm_registry": (
        r"CommandLine Error: Option '[^'\r\n]{1,256}' registered more than once!"
        r"|LLVM ERROR: inconsistency in registered CommandLine options"
    ),
    "build": (
        r"Wrong (?:manifest|Nano build|Nano revision|shard)|Changed kit file|Installed wheel differs|"
        r"Nano (?:kit .*|offline report) changed|Checkpoint digest mismatch|Screened source changed|"
        r"Invalid qualification (?:environment|inputs)|FAILED open or read|checksum did NOT match"
    ),
    "device": r"Expected (?:\d+ visible GPU|gfx90a)|Wrong Nano device|invalid device ordinal|No HIP GPUs",
    "container": (
        r"Missing Apptainer|container creation failed|mount .*failed|Wrong tokenizer mount|"
        r"Wrong (?:Nano )?model folder|FileNotFoundError:.*(?:/nano-tokenizer|/models|/bundle)"
    ),
    "capture": r"stream capture|capture failed|operation not permitted when stream is capturing",
    "replay": r"replay (?:failed|counts)|Missing .*replay|No mixed C4 replay|Nano graph failed",
    "parity": (
        r"(?:Greedy|Score|control) mismatch|Different (?:completion|scores)|NumericalMismatch|"
        r"(?:route|Cross-request|Restart|page|Boundary or prefill dispatch) drift|Refill isolation"
    ),
    "dispatch": r"Missing dispatch|Wrong .*dispatch|unexpected graph capture|Missing .*calls|Wrong policy",
    "evidence": r"Changed Nano prerequisite|Missing Nano rollback|Incomplete (?:graph|reference|finalist)",
}
PATTERNS = {name: re.compile(pattern, re.IGNORECASE) for name, pattern in SIGNALS.items()}
STATES = {
    "CANCELLED": "interrupted",
    "PREEMPTED": "interrupted",
    "TIMEOUT": "timeout",
    "DEADLINE": "timeout",
    "OUT_OF_MEMORY": "host_memory",
    "NODE_FAIL": "scheduler",
    "BOOT_FAIL": "scheduler",
    "REVOKED": "scheduler",
}


def scan(stream):
    """Bound memory even on long binary or malformed lines. Emit only fixed labels."""
    hints = set()
    carry = b""
    for block in iter(lambda: stream.readline(8192), b""):
        # A signature can start just before a chunk boundary. Keep a small
        # suffix of the same physical line only, even for binary log output.
        joined = carry + block
        carry = b"" if block.endswith(b"\n") else joined[-512:]
        line = joined.decode(errors="replace")
        for name, pattern in PATTERNS.items():
            if name not in hints and pattern.search(line):
                hints.add(name)
        if len(hints) == len(PATTERNS):
            break
    return sorted(hints)


def diagnose(state, exit_code, *, reason="", log=None):
    state = state.strip().partition(" ")[0]
    hints = []
    log_status = "absent"
    if log is not None:
        try:
            with log.open("rb") as stream:
                hints = scan(stream)
                log_status = "read" if stream.tell() else "empty"
        except OSError:
            log_status = "unreadable"

    if reason in {"DependencyNeverSatisfied", "InvalidDependency"}:
        cause = "dependency"
    elif state in STATES:
        cause = STATES[state]
    elif state == "FAILED" and re.fullmatch(r"[0-9]+:[0-9]+", exit_code):
        cause = "interrupted" if exit_code.partition(":")[2].strip("0") else "unknown"
    else:
        # Even COMPLETED/0:0 requires independent validation of worker and workload evidence.
        cause = "evidence"
    categories = list(dict.fromkeys([cause, *hints]))
    return dict(
        verified=False,
        accounting=cause,
        log=log_status,
        hints=hints,
        actions=[RECOVERY[name] for name in categories],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", required=True)
    parser.add_argument("--exit-code", required=True)
    parser.add_argument("--reason", default="")
    parser.add_argument("--log", type=Path)
    print(json.dumps(diagnose(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
