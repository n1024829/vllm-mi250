import hashlib
import importlib
import json
import os
from pathlib import Path

import pytest

from scripts import mi210_queue as q

START = 1_800_000_000
CLOCK = q.Booking(START, START + 8 * 3600)
OK = dict(protected=True, released=True, evidence=True)


def test_windows_and_boundaries():
    assert CLOCK.work < CLOCK.stop < CLOCK.poweroff < CLOCK.end
    assert CLOCK.window("primary", START + 600) == START + 7200
    assert CLOCK.window("prefill", START + 7600) == START + 14800
    with pytest.raises(ValueError):
        CLOCK.window("primary", START + 1361)
    with pytest.raises(ValueError):
        CLOCK.window("graph", CLOCK.work - 5839)
    with pytest.raises(ValueError):
        CLOCK.window("m29", START + 6460)
    with pytest.raises(ValueError):
        CLOCK.window("mini", CLOCK.work - 1640)
    with pytest.raises(ValueError):
        q.Booking(START, START + 16 * 3600 + 1)


def test_normal_and_no_time():
    queue = q.Queue(CLOCK)
    now = START + 100
    for job in ("primary", *q.SCREENS, "prefill", "combined", "docker", "profiles", "graph", "mini"):
        assert queue.select(now, clean=True) == job
        queue.begin(job, now, clean=True)
        with pytest.raises(ValueError):
            queue.select(now)
        queue.finish("complete", **OK)
        now += 4800 if job == "primary" else q.SCREENS.get(job, 10)
    assert queue.select(now, clean=True) is None
    assert queue.select(CLOCK.work) is None


def test_failure_handoffs_and_cross_build_limit():
    queue = q.Queue(CLOCK)
    now = START + 90
    queue.begin("primary", now)
    queue.finish("rejected", issue="graph", **OK)
    assert queue.select(now, clean=True) == "diagnostic"
    queue.begin("diagnostic", now)
    queue.finish("complete", **OK)
    queue.begin("prefill", now, pending=True)
    queue.finish("rejected", issue="mask", **OK)
    assert queue.select(now, blocked=["graph"]) == "docker"
    for revision in "abc":
        queue.begin("primary", now, issue="graph", revision=revision * 40)
        queue.finish("rejected", issue="graph", **OK)
    with pytest.raises(ValueError):
        queue.begin("primary", now, issue="graph", revision="d" * 40)
    queue.begin("prefill", now, issue="mask", revision="e" * 40)
    queue.finish("complete", **OK)
    assert queue.select(now, blocked=["combined", "graph", "profiles", "docker"]) == "mini"
    assert queue.begin("mini", now, blocked=["combined", "graph", "profiles", "docker"]) == now + 1440
    queue.finish("complete", **OK)
    assert queue.select(CLOCK.work - 450) is None


def test_repair_cannot_reset_budget_by_renaming_issue():
    queue = q.Queue(CLOCK)
    queue.begin("primary", START)
    queue.finish("rejected", issue="graph", **OK)
    queue.begin("primary", START + 10, issue="graph", revision="a" * 40)
    queue.finish("rejected", issue="renamed", **OK)
    assert queue.closed and queue.repairs == {"graph": ["a" * 40]}
    assert queue.failures == {"primary": "graph"}


@pytest.mark.parametrize("overrides", [{"evidence": "missing"}, {"issue": "unresolved"}])
def test_ambiguous_completion_stops_queue(overrides):
    queue = q.Queue(CLOCK)
    queue.begin("primary", START)
    queue.finish("complete", **(OK | overrides))
    assert queue.closed and not queue.passed


@pytest.mark.parametrize("condition", [*OK, "cancelled", "timeout", "incomplete"])
def test_stop(condition):
    queue = q.Queue(CLOCK)
    queue.begin("primary", START)
    values = OK.copy()
    if condition in OK:
        values[condition] = False
    queue.finish("complete" if condition in OK else condition, **values)
    with pytest.raises(ValueError):
        queue.select(START + 30)


def test_separate_launchers(tmp_path, monkeypatch):
    kit = tmp_path / "kit"
    kit.mkdir()
    for job, manifest in (
        ("primary", "FROZEN"),
        ("prefill", "REFRESH"),
        ("graph", "REFRESH"),
        ("mini", "FROZEN"),
    ):
        data = manifest.encode()
        (kit / "manifest.json").write_bytes(data)
        monkeypatch.setattr(q, manifest, hashlib.sha256(data).hexdigest())
        cmd = q.command(job, tmp_path, "nano", "mini", "evidence", "test-child", CLOCK.window(job, START))
        if job == "mini":
            assert cmd[2:4] == ["approved-boundaries", "mini"]
        else:
            assert cmd[-2:] == ["--campaign", "qualify-" + q.QUALIFY[job]]
            assert "--mini-boundaries" not in cmd
    with pytest.raises(ValueError):
        q.command("combined", tmp_path, "nano", "mini", "evidence", "test-child", START + 7200)


def test_stale_and_repaired_receipts(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    child = "current"
    root = tmp_path / child
    parent = root / "session.json"
    path = root / "jobs" / "nano" / "current-nano" / "status.json"
    path.parent.mkdir(parents=True)
    nano = dict(
        status="complete",
        manifest=q.FROZEN,
        target_checks="passed",
        http="passed",
        campaign="qualify-combined",
        boundary_stats=[1],
    )
    session = dict(
        nano=nano,
        status="complete",
        order=["nano"],
        attempted_order=["nano"],
        active=None,
        production_enabled=False,
        campaign=nano["campaign"],
    )
    for p, record in ((parent, session), (path, nano)):
        p.write_text(json.dumps(record))
        os.utime(p, (START, START))
    cutoff = START + 7200
    assert q.validate_primary(root, child, cutoff, START + 5000)
    for job in q.SCREENS:
        screen = importlib.import_module("mi210_" + job)
        screen.admit(session, 1500)
        with pytest.raises(RuntimeError):
            screen.admit(dict(session, attempted_order=["nano", "retry"]), 1500)
    os.utime(path, (START - 1, START - 1))
    with pytest.raises(ValueError):
        q.validate_primary(root, child, cutoff, START + 5000)


def test_independent_ticket(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    diagnostic = importlib.import_module("mi210_diagnostic")
    ticket = json.dumps(
        dict(
            run_id="primary",
            manifest=q.FROZEN,
            stage="http",
            failure=dict(arm="http", stage="rejected", manifest=q.FROZEN),
        )
    ).encode()
    result = json.dumps(json.loads(ticket)["failure"]).encode()
    proof = dict(
        result_sha256=hashlib.sha256(result).hexdigest(),
        parent="primary",
        run_id="new",
        job="diagnostic",
        ticket_sha256=hashlib.sha256(ticket).hexdigest(),
        released=True,
        stop_epoch=START + 1040,
    )
    diagnostic.admit(proof, ticket, result, "new", START + 1040, START + 1)
    for change in (dict(released=False), dict(run_id="old"), dict(ticket_sha256="bad")):
        with pytest.raises(RuntimeError):
            diagnostic.admit({**proof, **change}, ticket, result, "new", START + 1040, START + 1)
