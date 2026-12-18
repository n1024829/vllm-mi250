"""Offline checks for the single-job diagnostic and independent router follow-up."""
import hashlib
from zipfile import ZipFile

import pytest

from cdna2.io import save, sha
from scripts.mi210 import mini_next


def plans():
    common = dict(runtime="image", target="target", draft="draft")
    policy = dict(shutdown_reserve_s=4500, input_sha256="inputs", deadlines_s=dict(screen=1800, long=9900))
    cache = dict(common, mixed=False, policy=policy)
    router = dict(common, reserve_s=4500, servers=dict.fromkeys(mini_next.ARMS), inputs="inputs",
                  micro_s=900, launch_s=2700)
    return cache, router


def test_cache_first_then_two_matched_trios():
    queue = mini_next.sequence(*plans())
    steps = queue["steps"]
    assert queue["execution_authorized"] is False
    assert steps == [dict(package="drafttail1", job="long-headroom", limit_s=9900,
                          minimum_remaining_s=14400)]
    assert queue["startup_limit_s"] == 90*60
    assert queue["total_limit_s"] == 330*60
    followup = queue["followup"]
    assert followup["execution_authorized"] is False
    assert followup["minimum_session_s"] == 360*60
    steps = followup["steps"]
    assert [s["package"] for s in steps] == ["wave64"]*7
    assert [s["job"] for s in steps] == [
        "micro",
        "bf16-0", "argmax-0", "packed-0", "packed-1", "argmax-1", "bf16-1",
    ]
    assert steps[0]["review_before"] == "close-256k"
    assert [s["job"] for s in steps if s.get("report_after")] == ["packed-0", "bf16-1"]
    assert all(s["minimum_remaining_s"] == s["limit_s"]+4500 for s in steps)
    assert sum(s["limit_s"] for s in steps)+4500 == followup["minimum_session_s"]


def test_reject_diagnostic_outside_launcher_budget():
    cache, router = plans()
    cache["policy"]["deadlines_s"]["long"] += 1
    with pytest.raises(ValueError, match="launcher"):
        mini_next.sequence(cache, router)


def test_deployment_matches_study_and_inputs(tmp_path, monkeypatch):
    prep = tmp_path/mini_next.PREP
    ready = prep/"ready"
    ready.mkdir(parents=True)
    inputs = tmp_path/mini_next.INPUTS
    inputs.parent.mkdir(parents=True)
    inputs.write_bytes(b"fixture")
    payload = ready/"payload.zip"
    with ZipFile(payload, "w") as z:
        z.writestr("mini.zip", b"study")
        z.write(inputs, "inputs.private.json")
    index = prep/"launcher-sha256.json"
    save(index, {"payload.zip": sha(payload)})
    monkeypatch.setattr(mini_next, "LAUNCHER_SHA256", sha(index))
    study = hashlib.sha256(b"study").hexdigest()
    assert mini_next.checked_launcher(tmp_path, study) == sha(payload)
    with pytest.raises(ValueError, match="deployment"):
        mini_next.checked_launcher(tmp_path, "stale")
    inputs.write_bytes(b"changed")
    with pytest.raises(ValueError, match="deployment"):
        mini_next.checked_launcher(tmp_path, study)
    payload.write_bytes(b"changed")
    with pytest.raises(ValueError, match="launcher"):
        mini_next.checked_launcher(tmp_path, study)
    save(index, {"payload.zip": sha(payload)})
    with pytest.raises(ValueError, match="index"):
        mini_next.checked_launcher(tmp_path, study)


@pytest.mark.parametrize("field", ["runtime", "target", "draft", "inputs", "reserve_s", "servers"])
def test_mismatched_packages_rejected(field):
    cache, router = plans()
    router[field] = "wrong"
    with pytest.raises(ValueError, match="Incompatible"):
        mini_next.sequence(cache, router)


def test_changed_archive_refused_before_open(tmp_path):
    archive = tmp_path/mini_next.RELEASES["wave64"][0]
    archive.parent.mkdir(parents=True)
    archive.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed wave64 archive"):
        mini_next.checked(tmp_path, "wave64")
