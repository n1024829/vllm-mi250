"""Fault injection using private-log stand-ins, with no Slurm or GPU dependency."""

import json

import pytest

from scripts.slurm_diagnose import RECOVERY, diagnose


@pytest.mark.parametrize(
    ("state", "code", "reason", "accounting"),
    [
        ("FAILED", "1:0", "", "unknown"),
        ("FAILED", "0:9", "", "interrupted"),
        ("CANCELLED by 555", "0:0", "", "interrupted"),
        ("CANCELLED", "0:0", "DependencyNeverSatisfied", "dependency"),
        ("OUT_OF_MEMORY", "0:9", "", "host_memory"),
        ("TIMEOUT", "0:15", "", "timeout"),
        ("NODE_FAIL", "0:0", "", "scheduler"),
        ("COMPLETED", "0:0", "", "evidence"),
        ("COMPLETED", "1:0", "", "evidence"),
        ("FAILED", "invalid", "", "evidence"),
        ("UNKNOWN", "", "", "evidence"),
    ],
)
def test_accounting_never_qualifies(state, code, reason, accounting):
    report = diagnose(state, code, reason=reason)
    assert report == dict(
        verified=False, accounting=accounting, log="absent", hints=[], actions=[RECOVERY[accounting]]
    )


@pytest.mark.parametrize(
    ("line", "category"),
    [
        ("slurmstepd: Detected 1 oom_kill event", "host_memory"),
        ("torch.OutOfMemoryError: HIP out of memory", "device_memory"),
        ("ModuleNotFoundError: No module named foo", "dependency_missing"),
        ("LLVM ERROR: inconsistency in registered CommandLine options", "llvm_registry"),
        ("ValueError: Wrong manifest checksum", "build"),
        ("Installed wheel differs at x.py", "build"),
        ("Expected 1 visible GPU(s)", "device"),
        ("FATAL: container creation failed", "container"),
        ("FileNotFoundError: [Errno 2] '/nano-tokenizer'", "container"),
        ("operation not permitted when stream is capturing", "capture"),
        ("ValueError: Wrong C4 replay counts", "replay"),
        ("ValueError: Different scores", "parity"),
        ("ValueError: Wrong Nano model or dispatch plan", "dispatch"),
        ("DependencyNeverSatisfied", "dependency"),
        ("TimeoutExpired", "timeout"),
        ("InterruptedError", "interrupted"),
        ("Changed Nano prerequisite", "evidence"),
    ],
)
def test_private_signatures(tmp_path, line, category):
    path = tmp_path / "private.log"
    path.write_bytes(b"\xff" * 100000 + b"\n" + (line + " operator@example.com\n").encode() * 2)
    report = diagnose("FAILED", "1:0", log=path)
    assert report["hints"] == [category]
    assert report["actions"] == [RECOVERY["unknown"], RECOVERY[category]]
    assert "example.com" not in json.dumps(report)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("oom_kill 0\noom_group_kill 0\nDetected 0 oom_kill events", []),
        ("oom_kill 0\nHIP out of memory", ["device_memory"]),
        ("oom_kill 12", ["host_memory"]),
        ("oom_group_kill 1", ["host_memory"]),
        ("oom-kill:constraint=CONSTRAINT_MEMCG", ["host_memory"]),
    ],
)
def test_sigkill_does_not_imply_oom(tmp_path, text, expected):
    path = tmp_path / "events"
    path.write_text(text)
    report = diagnose("FAILED", "0:9", log=path)
    assert report["accounting"] == "interrupted"
    assert report["hints"] == expected
    assert not report["verified"]


def test_llvm_abort_after_optional_import(tmp_path):
    path = tmp_path / "private.log"
    prefix = b"ImportError: optional extension unavailable\n"
    path.write_bytes(
        prefix
        + b"x" * (8192 - len(prefix) - 10)
        + b"CommandLine Error: Option 'private-option' registered more than once!\n"
    )
    report = diagnose("FAILED", "1:0", log=path)
    assert report["hints"] == ["dependency_missing", "llvm_registry"]
    assert report["accounting"] == "unknown" and report["verified"] is False
    assert "private-option" not in json.dumps(report)


def test_failures_take_priority_over_log_contents(tmp_path):
    path = tmp_path / "sensitive"
    report = diagnose("FAILED", "1:0", log=path)
    assert report["log"] == "unreadable" and "sensitive" not in json.dumps(report)
    path.write_text("PR_NIGHT_PASS graph fake\nMissing Apptainer\nTimeoutError")
    report = diagnose("NODE_FAIL", "1:0", log=path)
    assert report["accounting"] == "scheduler"
    assert report["hints"] == ["container", "timeout"]
    assert report["verified"] is False


@pytest.mark.parametrize("offset", [1, 7, 16])
def test_split_signature_stays_within_one_line(tmp_path, offset):
    path = tmp_path / "private.log"
    path.write_bytes(b"\xff" * (8192 * 3 - offset) + b"hipErrorOutOfMemory\nMissing secret\nreplay")
    report = diagnose("FAILED", "1:0", log=path)
    assert report["hints"] == ["device_memory"]
    assert "secret" not in json.dumps(report)
