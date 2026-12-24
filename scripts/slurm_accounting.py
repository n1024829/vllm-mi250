"""Read one private Slurm snapshot pair. Never submit, cancel or qualify work."""

import argparse
import json
import re
from pathlib import Path

TERMINAL = {
    "BOOT_FAIL",
    "CANCELLED",
    "COMPLETED",
    "DEADLINE",
    "FAILED",
    "NODE_FAIL",
    "OUT_OF_MEMORY",
    "PREEMPTED",
    "REVOKED",
    "TIMEOUT",
}


def reconcile(job, queue, accounting):
    """Only accept a single non-array job. Treat every live queue row as a hold."""
    result = dict(verified=False, retry=False, action="refresh_snapshots")
    if not re.fullmatch("[1-9][0-9]*", job):
        return result
    if queue:
        if queue == f"{job}|COMPLETING\n":
            result.update(action="check_cleanup_with_operator")
        elif queue in (f"{job}|RUNNING\n", f"{job}|PENDING\n"):
            result.update(action="wait_for_scheduler")
        return result

    rows = {}
    for line in accounting.splitlines():
        fields = line.split("|")
        if len(fields) != 3:
            return result
        key, state, code = fields
        if key in rows or not re.fullmatch(job + r"(?:\.(?:batch|extern|[0-9]+))?", key):
            return result
        if re.fullmatch(r"CANCELLED by [0-9]+", state):
            state = "CANCELLED"
        if state not in TERMINAL or not re.fullmatch(r"[0-9]{1,3}:[0-9]{1,3}", code):
            return result
        status, signal = map(int, code.split(":"))
        if status > 255 or signal > 64:
            return result
        rows[key] = state, status, signal
    if job not in rows:
        return result

    parent = rows[job][0]
    killed = any(signal == 9 for _, _, signal in rows.values())
    oom = any(state == "OUT_OF_MEMORY" for state, _, _ in rows.values())
    if oom:
        action = "inspect_memory_accounting"
    elif killed:
        action = "investigate_sigkill"
    elif any(row != ("COMPLETED", 0, 0) for row in rows.values()):
        action = "inspect_failure"
    else:
        action = "inspect_worker_receipts"
    result.update(action=action, parent=parent, sigkill=killed, reported_oom=oom)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job")
    parser.add_argument("queue", type=Path)
    parser.add_argument("accounting", type=Path)
    args = parser.parse_args()
    try:
        queue, accounting = (path.read_text(encoding="ascii") for path in (args.queue, args.accounting))
    except (OSError, UnicodeError):
        parser.exit(1, "Cannot read snapshots\n")
    print(json.dumps(reconcile(args.job, queue, accounting)))


if __name__ == "__main__":
    main()
