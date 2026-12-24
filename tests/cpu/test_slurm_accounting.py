"""Synthetic scheduler snapshots only."""

from scripts.slurm_accounting import reconcile


def test_queue_overrides_terminal_accounting():
    for state, action in [
        ("COMPLETING", "check_cleanup_with_operator"),
        ("RUNNING", "wait_for_scheduler"),
        ("PENDING", "wait_for_scheduler"),
        ("UNKNOWN", "refresh_snapshots"),
    ]:
        result = reconcile("12", f"12|{state}\n", "12|FAILED|0:9\n")
        assert result == dict(action=action, verified=False, retry=False)


def test_signal_and_oom_are_independent_observations():
    text = "12|FAILED|0:9\n"
    result = reconcile("12", "", text)
    assert result["action"] == "investigate_sigkill"
    assert result["sigkill"] and not result["reported_oom"]
    result = reconcile("12", "", text + "12.batch|OUT_OF_MEMORY|1:0\n")
    assert result["action"] == "inspect_memory_accounting"
    assert result["sigkill"] and result["reported_oom"]
    assert not reconcile("12", "", "12|FAILED|137:0")["sigkill"]


def test_no_pass_even_when_parent_succeeds():
    parent = "12|COMPLETED|0:0\n"
    for step, action in [
        ("", "inspect_worker_receipts"),
        ("12.0|FAILED|0:9", "investigate_sigkill"),
        ("12.extern|CANCELLED by 12345|0:0", "inspect_failure"),
    ]:
        result = reconcile("12", "", parent + step)
        assert result["action"] == action
        assert not result["verified"] and not result["retry"]
        assert "12345" not in str(result)


def test_reject_ambiguous_or_stale_records():
    row = "12|FAILED|0:9\n"
    for text in [
        "",
        row * 2,
        "12.batch|FAILED|0:9",
        row + "13|FAILED|0:9",
        row + "12.batch|COMPLETING|0:0",
        row + "12.0|FAILED|0:90",
        row + "private",
    ]:
        assert reconcile("12", "", text) == dict(action="refresh_snapshots", verified=False, retry=False)
