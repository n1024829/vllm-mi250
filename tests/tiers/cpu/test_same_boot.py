"""Exercise single-boot ordering without deployment inputs or device access."""
from copy import deepcopy
from zipfile import ZipFile

import pytest

from cdna2.io import save, sha
from scripts.mi210 import combined_next, mini_next, same_boot as sb


def parent():
    common = dict(runtime="pinned", target="mini", draft="dspark")
    cache = dict(common, mixed=False, policy=dict(input_sha256="inputs", shutdown_reserve_s=4500,
                                                 deadlines_s=dict(long=9900)))
    router = dict(common, reserve_s=4500, servers=dict.fromkeys(sb.ARMS), inputs="inputs",
                  micro_s=900, launch_s=2700)
    return mini_next.sequence(cache, router)


def test_combined_uses_one_reserve():
    plan = sb.combined(parent())
    assert plan["boots"] == 1 and plan["execution_authorized"] is False
    assert plan["total_limit_s"] == 660*60 == sum(step["limit_s"] for step in plan["steps"]) + (
        plan["startup_limit_s"] + plan["review_s"] + plan["shutdown_reserve_s"])
    assert [s["job"] for s in plan["steps"]] == [
        "long-headroom", "micro", "bf16-0", "argmax-0", "packed-0", "packed-1", "argmax-1", "bf16-1"]
    assert [s["minimum_remaining_s"]//60 for s in plan["steps"]] == [240, 90, 210, 165, 120, 210, 165, 120]
    assert [s["job"] for s in plan["steps"] if s.get("report_after")] == ["packed-0", "bf16-1"]
    assert "followup" not in plan


@pytest.mark.parametrize("change", [dict(job="argmax-1"), dict(order=1), dict(limit_s=1),
                                    dict(report_after=True), dict(package="drafttail1")])
def test_reject_wrong_arm_or_budget(change):
    plan = parent()
    plan["followup"]["steps"][1].update(change)
    with pytest.raises(ValueError):
        sb.combined(plan)


def test_long_review_and_guest_admission(tmp_path):
    record = {"long-headroom": dict(complete=True, synthetic=False, ok=True), "graph_memory": dict(version=1)}
    sb.reviewed("micro", sb.LONG, record)
    for changed in ({"graph_memory": dict(version=1, stop=dict(reason="failed"))},
                    {"graph_memory": dict(evidence_error="invalid")},
                    {sb.LONG: dict(complete=False, ok=False, synthetic=False)},
                    {sb.LONG: dict(complete=True, ok=True, synthetic=True)}):
        with pytest.raises(ValueError):
            sb.reviewed("micro", sb.LONG, dict(record, **changed))
    with pytest.raises(ValueError):
        sb.prior("micro", tmp_path)
    (tmp_path/"long-headroom.ok").touch()
    save(tmp_path/"report.json", dict(complete=True, synthetic=True))
    with pytest.raises(ValueError):
        sb.prior("micro", tmp_path)
    save(tmp_path/"report.json", record[sb.LONG])
    sb.prior("micro", tmp_path)
    with pytest.raises(ValueError):
        sb.prior("bf16-0", tmp_path)
    (tmp_path/"micro").mkdir()
    with pytest.raises(ValueError):
        sb.prior("micro", tmp_path)


def test_report_gate_and_cli():
    assert "--timing" not in sb.wave_args("micro", 123, "manifest")
    for job in sb.ROUTERS:
        args = sb.wave_args(job, 123, "manifest")
        assert args[3:5] == [job.split("-")[0], "/results/run"]
        assert args[-6:] == ["--order", job[-1], "--timing", "/timing", "--inputs", "/inputs/inputs.private.json"]
    result = dict(job="packed-0", verified=True, serving=dict(output_parity=True))
    sb.reviewed("packed-1", "packed-0", result)
    for wrong in ("bf16-1", "argmax-0"):
        with pytest.raises(ValueError):
            sb.reviewed(wrong, "packed-0", result)
    result["serving"]["output_parity"] = False
    with pytest.raises(ValueError):
        sb.reviewed("packed-1", "packed-0", result)


def test_combined_delivery(tmp_path, monkeypatch):
    plan = dict(parent(), launcher="old", packages={"wave64": {}})
    old, ready = tmp_path/"old", tmp_path/combined_next.PREP/"ready"
    old.mkdir()
    ready.mkdir(parents=True)
    src = tmp_path/"scripts/mi210/same_boot.py"
    src.parent.mkdir(parents=True)
    src.write_text("same_boot.py")
    with ZipFile(ready/"payload.zip", "w") as z:
        for name in ("mini.zip", "wave.zip", "same_boot.py", "protect.py", "supervise.py"):
            (ready/name).write_text(name)
            z.write(ready/name, name)
    members = {p.name: sha(p) for p in ready.iterdir() if p.name != "payload.zip"}
    save(old/"sealed.json", dict(files={"mini.zip": members["mini.zip"]}))
    plan["packages"]["wave64"]["sha256"] = members["wave.zip"]
    monkeypatch.setattr(combined_next.graph_next, "queue", lambda root: deepcopy(plan))
    save(ready/"sealed.json", dict(payload=sha(ready/"payload.zip"), files=members))
    index = ready.with_name("ready-sha256.json")
    save(index, {p.name: sha(p) for p in ready.iterdir()})
    monkeypatch.setattr(combined_next, "INDEX", sha(index))
    assert combined_next.queue(tmp_path)["payload_sha256"] == sha(ready/"payload.zip")
    plan["packages"]["wave64"]["sha256"] = "wrong"
    with pytest.raises(ValueError, match="deployment"):
        combined_next.queue(tmp_path)
    (ready/"protect.py").write_text("wrong")
    with pytest.raises(ValueError, match="launcher file"):
        combined_next.queue(tmp_path)
