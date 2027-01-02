"""Verify actual allocation intervals for a single-node MI210 experiment.

Input is normalized by the receipt reader, which must verify evidence scope,
expand host lists, check the queue and bind the target to the launch receipt.
Use whole UTC epoch seconds. Never substitute predicted times or requested TRES.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass

_TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL"}


@dataclass(frozen=True)
class Allocation:
    job_id: str
    partition: str
    nodes: tuple[str, ...]
    state: str
    start: int | None
    end: int | None
    exit_code: str | None
    cpus: int | None
    gpus: int | None


def _positive(value: object) -> bool:
    return type(value) is int and value > 0


def _name(value: str) -> bool:
    return (
        isinstance(value, str)
        and value.lower() not in {"unknown", "none", "null", "n/a"}
        and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", value) is not None
    )


def _check(row: Allocation, target: Allocation) -> None:
    def reject(reason: str) -> None:
        raise ValueError(f"job {row.job_id}: {reason}")

    if (
        not isinstance(row.job_id, str)
        or not re.fullmatch(r"[1-9][0-9]*", row.job_id)
        or not _name(row.partition)
    ):
        reject("invalid job or partition")
    if row.state == "PENDING":
        if row.nodes != () or any(
            x is not None for x in (row.start, row.end, row.exit_code, row.cpus, row.gpus)
        ):
            reject("ambiguous pending allocation")
        return
    if (
        not isinstance(row.nodes, tuple)
        or not row.nodes
        or not all(_name(node) for node in row.nodes)
        or len(set(row.nodes)) != len(row.nodes)
        or not _positive(row.cpus)
        or type(row.gpus) is not int
        or row.gpus < 0
        or not _positive(row.start)
    ):
        reject("missing actual placement, resources or start")
    if row.state == "RUNNING":
        if row.end is not None or row.exit_code is not None:
            reject("unexpected live end or exit")
    else:
        if row.state not in _TERMINAL or not _positive(row.end) or row.end < row.start:
            reject("unknown state or invalid end")
        if not isinstance(row.exit_code, str) or not re.fullmatch(
            r"(0|[1-9][0-9]{0,2}):(0|[1-9][0-9]{0,2})", row.exit_code
        ):
            reject("invalid exit")
        status, signal = map(int, row.exit_code.split(":"))
        if status > 255 or signal > 127 or (row.state == "COMPLETED" and row.exit_code != "0:0"):
            reject("inconsistent exit")
        # Even a sub-second failed CPU allocation occupies its entire recorded second.
        if row.end == row.start and not (
            row.job_id != target.job_id
            and row.state == "FAILED"
            and status != 0
            and row.gpus == 0
            and row.nodes == target.nodes
        ):
            reject("unverified zero-duration allocation")
    if row.job_id == target.job_id:
        if row != target:
            reject("receipt mismatch")
    elif target.nodes[0] in row.nodes:
        if row.start <= target.end and (row.end is None or row.end >= target.start):
            reject("overlapping or touching allocation")


def _snapshot(rows: Iterable[Allocation], target: Allocation) -> dict[str, Allocation]:
    jobs = {}
    for row in rows:
        _check(row, target)
        if row.job_id in jobs:
            raise ValueError(f"duplicate job {row.job_id}")
        jobs[row.job_id] = row
    if jobs.get(target.job_id) != target:
        raise ValueError("missing successful target")
    return jobs


def verify_isolation(target: Allocation, recorded: Iterable[Allocation], audit: Iterable[Allocation]) -> None:
    """Raise ValueError unless both post-run snapshots prove strict separation.

    Supply every allocation in scope before deduplication. A pending row in the
    receipt must resolve in the independent audit. Never infer from disappearance.
    """
    if (
        target.state != "COMPLETED"
        or target.exit_code != "0:0"
        or target.partition != "MI210"
        or not isinstance(target.nodes, tuple)
        or len(target.nodes) != 1
        or target.cpus != 64
        or target.gpus != 1
    ):
        raise ValueError("invalid MI210 target")
    _check(target, target)
    first = _snapshot(recorded, target)
    fresh = _snapshot(audit, target)
    for job_id, row in fresh.items():
        if row.state == "PENDING":
            raise ValueError(f"unresolved job {job_id}")
        old = first.get(job_id)
        if old is None or old.state == "PENDING":
            if row.start <= target.end or (old is not None and old.partition != row.partition):
                raise ValueError(f"inconsistent new allocation {job_id}")
        elif old.state == "RUNNING":
            if (row.partition, row.nodes, row.start, row.cpus, row.gpus) != (
                old.partition,
                old.nodes,
                old.start,
                old.cpus,
                old.gpus,
            ):
                raise ValueError(f"changed live allocation {job_id}")
        elif old != row:
            raise ValueError(f"changed terminal allocation {job_id}")
    if first.keys() - fresh.keys():
        raise ValueError("missing allocation in audit")
