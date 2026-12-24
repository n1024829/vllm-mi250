"""Recovery drills. Simulate uncertain side effects without contacting external services."""

import sys
from types import SimpleNamespace

import pytest

from scripts import pr_night as night
from scripts import pr_night_nano as nano


@pytest.mark.parametrize("state", ["finished", "active.json", "pid"])
def test_worker_restart_preserves_prior_campaign(tmp_path, state):
    marker = tmp_path / state
    marker.write_bytes(b"old")
    with pytest.raises(night.Stop):
        night.claim_worker(tmp_path)
    assert marker.read_bytes() == b"old"
    assert (tmp_path / "pid").exists() == (state == "pid")


def test_worker_claim_is_one_shot(tmp_path):
    night.claim_worker(tmp_path)
    with pytest.raises(night.Stop, match="Interrupted"):
        night.claim_worker(tmp_path)


def test_stale_submission_receipt_blocks_both_paths(tmp_path):
    active = tmp_path / "active.json"
    active.write_bytes(b"{")
    campaign = night.NanoBatch(tmp_path, None, None)
    with pytest.raises(night.Stop, match="previous batch"):
        campaign.enqueue({"nano-graph": {}})
    with pytest.raises(night.Stop, match="previous job"):
        campaign.track(7, "a" * 40, "graph", tmp_path, "old", lambda: pytest.fail("submitted"), "MI210")
    assert active.read_bytes() == b"{"


def test_lost_launcher_reply_blocks_duplicate_start(tmp_path, monkeypatch):
    monkeypatch.setattr(night, "ROOT", tmp_path)
    monkeypatch.setattr(night.os, "umask", lambda *_: None)
    monkeypatch.setattr(night, "serial_login", lambda: None)
    monkeypatch.setattr(night, "setup", lambda: "test")
    monkeypatch.setattr(night, "queue", lambda *_: [{}])
    monkeypatch.setitem(sys.modules, "fcntl", SimpleNamespace(flock=lambda *_: None, LOCK_EX=1))
    monkeypatch.setattr(sys, "argv", ["pr-night", "start"])
    (tmp_path / "runtime.sha256").touch()
    calls = []

    def lost(*args, **kwargs):
        calls.append(args[0])
        raise TimeoutError

    monkeypatch.setattr(night, "run", lost)
    with pytest.raises(TimeoutError):
        night.main()
    with pytest.raises(night.Stop, match="previous campaign"):
        night.main()
    assert calls == ["tmux"]


def test_duplicate_scheduler_id_preserves_ambiguous_entry(tmp_path, monkeypatch):
    batch = night.NanoBatch(tmp_path, None, "test")
    plan = {}
    for name in ("nano-graph", "nano-c1"):
        (tmp_path / name).mkdir()
        n = nano.STAGES[name].pr
        plan[name] = dict(number=n, head=dict(sha=nano.PINS[n][0]), labels=[dict(name="ready-gpu")])
    monkeypatch.setattr(night, "api", lambda *_: dict(id=1))
    monkeypatch.setattr(night, "check_head", lambda pr, *_: pr)
    monkeypatch.setattr(night, "run", lambda *a, **k: "13")
    with pytest.raises(night.Stop, match="Repeated Slurm job ID"):
        batch.enqueue(plan)
    pending = nano.read(batch.record)["batch"]
    assert pending["nano-graph"]["job"] == "13"
    assert pending["nano-c1"]["job"] is None
    with pytest.raises(night.Stop, match="previous batch"):
        batch.enqueue(plan)


@pytest.mark.parametrize("reply", [None, [], {}, dict(id=321), dict(id=123), dict(id=123, body="stale")])
def test_unconfirmed_delivery_keeps_local_result(tmp_path, monkeypatch, reply):
    attempts = []

    def patch(*args, **kwargs):
        attempts.append((args, kwargs))
        return reply

    monkeypatch.setattr(night, "github", patch)
    monkeypatch.setattr(night.time, "sleep", lambda _: None)
    night.Campaign(tmp_path, None, None).report_result(7, 123, "failure", tmp_path)
    assert len(attempts) == 2 and attempts[0] == attempts[1]
    assert nano.read(tmp_path / "github-result.json") == dict(comment=123, body="failure")


def test_stale_comment_cannot_override_failed_accounting(tmp_path):
    sha = "a" * 40
    result = dict(passed=True, state="COMPLETED", exit="0:0", partition="MI210")
    text = night.result_summary("graph", "12", result, tmp_path)
    body = f"Planned graph check at {sha} (MI210)\n\n{text}"
    for changed in (body.replace("0:0", "1:0"), body.replace("COMPLETED", "FAILED"), body.split("Slurm")[0]):
        row = dict(user=dict(login="test"), body=changed)
        assert not night.current_passes([row], "test", sha, ["graph"], "MI210")
    for fault in ({"exit": "0:9"}, {"state": "FAILED"}, {"partition": None}, {"passed": "true"}):
        report = night.result_summary("graph", "12", result | fault, tmp_path)
        assert "**Passed**" not in report and "Verified gfx90a" not in report


@pytest.mark.parametrize("prefix", ["commit ", "PR_NIGHT_STARTED ", "PR_NIGHT_PASS "])
@pytest.mark.parametrize("width", [510, 511, 512, 1024])
def test_conflicting_record_cannot_disappear_at_read_limit(tmp_path, prefix, width):
    sha = "a" * 40
    path = tmp_path / "slurm.log"
    first = f"commit {sha} on MI210 job 71\nPR_NIGHT_STARTED graph\n"
    last = f"PR_NIGHT_PASS graph {sha}\n"
    path.write_text(first + prefix.ljust(width, "x") + "\n" + last)
    assert night.probe_evidence(path, "graph", sha, allocation=("MI210", "71")) == (False, False)
    # A continuation of an ordinary line is never a separate record.
    path.write_text(first + "x" * 512 + prefix.ljust(width, "x") + "\n" + last)
    assert night.probe_evidence(path, "graph", sha, allocation=("MI210", "71")) == (True, True)


@pytest.mark.parametrize("state", ["FAILED", "COMPLETED"])
@pytest.mark.parametrize("header", ["", "MI210 job 72", "MI250 job 71"])
def test_unrelated_log_cannot_qualify_or_authorize_repair(tmp_path, monkeypatch, state, header):
    sha = "a" * 40
    first = f"commit {sha} on {header}\n" if header else ""
    (tmp_path / "slurm.log").write_text(first + f"PR_NIGHT_STARTED graph\nPR_NIGHT_PASS graph {sha}\n")
    monkeypatch.setattr(night, "run", lambda *a, **k: "")
    monkeypatch.setattr(
        night, "account", lambda job: (state, "0:0" if state == "COMPLETED" else "1:0", "MI210")
    )
    campaign = night.Campaign(tmp_path, None, None)
    result = campaign.track(7, sha, "graph", tmp_path, "night-test", lambda: "71", night.AUTO)
    assert not result["passed"] and not result["ran"]


@pytest.mark.parametrize(
    "probe,partition", [("gpu", "MI250"), ("nano-graph", "MI210"), ("device", "private")]
)
def test_report_withholds_wrong_partition(tmp_path, probe, partition):
    result = dict(passed=True, state="COMPLETED", exit="0:0", partition=partition)
    report = night.result_summary(probe, "12", result, tmp_path)
    assert "**Passed**" not in report and "· private ·" not in report
