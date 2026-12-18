"""Offline checks for the two independent packages in the next MI210 session."""
import pytest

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
    assert [s["package"] for s in steps] == ["cache1"]*3 + ["wave64"]*7
    assert [s["job"] for s in steps] == [
        "boundary", "headroom", "long-headroom", "micro",
        "bf16-0", "argmax-0", "packed-0", "packed-1", "argmax-1", "bf16-1",
    ]
    assert steps[3]["review_before"] == "close-256k"
    assert [s["job"] for s in steps if s.get("report_after")] == ["packed-0", "bf16-1"]
    assert all(s["minimum_remaining_s"] == s["limit_s"]+4500 for s in steps)
    assert queue["total_limit_s"] == 585*60
    assert sum(s["limit_s"] for s in steps[3:])+4500 == 360*60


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
