import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import pytest

from scripts import mi210_followup as f
from scripts import mi210_probe as probe

START = 1800000000
CLOCK = f.Booking(START, START + 8 * 3600)
OK = dict(released=True, protected=True, evidence=True, healthy=True)


def queue():
    return f.Followup(CLOCK)


def restore(q):
    data = json.loads(json.dumps(asdict(q)))
    return f.Followup(f.Booking(**data.pop("booking")), **data)


def test_independent_while_repairing_then_take_ready_build():
    q = queue()
    q.begin("softmax", START)
    q.finish("rejected", issue="words", affected=["experts"], **OK)
    q = restore(q)
    q.begin("wave", START + 50)
    with pytest.raises(ValueError):
        q.select(START + 51)
    q.offer("softmax", "words", "a" * 40, "b" * 64, verified=True)
    assert q.active == "wave"
    q.finish("complete", **OK)
    q = restore(q)
    assert q.select(START + 260) == "softmax"
    with pytest.raises(ValueError):
        q.begin("softmax", START + 260, build={})
    q.begin("softmax", START + 260, build=q.ready["words"])
    q.finish("complete", **OK)
    assert not q.holds
    assert q.select(START + 500) == "convolution"
    assert len(q.rounds["words"]) == 1


def test_second_dependency_blocks_ready_fix():
    q = queue()
    q.begin("softmax", START)
    q.finish("rejected", issue="words", **OK)
    q.begin("wave", START + 60)
    q.offer("softmax", "words", "a" * 40, "b" * 64, verified=True)
    q.finish("rejected", issue="shared", affected=["softmax", "experts"], **OK)
    assert q.select(START + 200) == "convolution"
    q.offer("wave", "shared", "c" * 40, "d" * 64, verified=True)
    q.begin("wave", START + 200, build=q.ready["shared"])
    with pytest.raises(ValueError):
        q.offer("wave", "shared", "e" * 40, "f" * 64, verified=True)
    q.finish("complete", **OK)
    assert q.select(START + 300) == "softmax"


def test_same_issue_budget_survives_restart_and_delay():
    q = queue()
    q.begin("softmax", START)
    q.finish("rejected", issue="words", **OK)
    for j in ("wave", "convolution"):
        q.begin(j, START + 20)
        q.finish("complete", **OK)
    for c in "abc":
        with pytest.raises(ValueError):
            q.offer("softmax", "words", c * 40, c * 64, verified=False)
        q.offer("softmax", "words", c * 40, c * 64, verified=True)
        q.begin("softmax", START + 90, build=q.ready["words"])
        q.finish("rejected", issue="words", **OK)
        q = restore(q)
        with pytest.raises(ValueError):
            q.offer("softmax", "words", c * 40, "f" * 64, verified=True)
    with pytest.raises(ValueError):
        q.offer("softmax", "words", "d" * 40, "d" * 64, verified=True)
    assert q.select(START + 500) == "experts"


def test_advisory_and_orderly_docker_overrun_then_continue():
    q = queue()
    now = START + 600
    for j in (*f.MODULES, "graph"):
        q.begin(j, now)
        q.finish("complete", **OK)
        now += 600
    end = q.begin("docker", now) - f.RESERVE
    assert end == now + 900
    lines = [
        f"{event} {name} {now + i * 80 + offset}"
        for i, name in enumerate(f.DOCKER_STEPS)
        for event, offset in (("begin", 0), ("done", 60))
    ]
    assert int(lines[-1].split()[-1]) > now + f.ESTIMATE["docker"]
    assert f.migration_status("docker", lines, 0, now, end) == "complete"
    partial = lines[:-2] + [f"yield plugin {now + 640}"]
    assert f.migration_status("docker", partial, 75, now, end) == "overrun"
    for bad, code in [
        (lines[:-1], 0),
        (lines, 75),
        (partial, 0),
        (partial[:-1], 75),
        ([f"yield smoke-default {now + 10}"], 75),
        (partial + [lines[-1]], 75),
        ([f"yield smoke-default {end}"], 75),
    ]:
        with pytest.raises(ValueError):
            f.migration_status("docker", bad, code, now, end)
    q.finish("overrun", orderly=True, **OK)
    assert "docker" in q.incomplete and "docker" not in q.passed
    assert q.select(end) == "profiles"
    q.begin("profiles", end)
    q.finish("rejected", issue="teacher", **OK)
    assert q.select(end + 2000) == "mini"


@pytest.mark.parametrize(
    "condition", [*OK, "timeout", "hang", "cancelled", "incomplete", "overrun", "unknown"]
)
def test_no_unsafe_continuation(condition):
    q = queue()
    q.begin("softmax", START)
    checks = OK.copy()
    if condition in checks:
        checks[condition] = False
        q.finish("overrun", orderly=True, **checks)
    else:
        q.finish(condition, **checks)
    assert q.closed
    with pytest.raises(ValueError):
        q.select(START + 60)


def test_yield_only_at_safe_checkpoints():
    from scripts.mi210_profiles import arm_fits

    assert arm_fits(START + 420, START)
    assert not arm_fits(START + 419, START)
    with pytest.raises(ValueError):
        arm_fits(START, START)
    probe.checkpoint(START, START + 500, 500, START + 440, 440)
    with pytest.raises(probe.YieldProbe):
        probe.checkpoint(START, START + 500, 500, START + 450, 450)
    with pytest.raises(ValueError):
        probe.checkpoint(START, START + 500, 500, START + 500, 500)


def test_holds_and_short_window():
    q = queue()
    q.begin("softmax", START)
    q.finish("rejected", issue="shared", affected=["wave", "experts", "convolution", "graph"], **OK)
    assert q.select(START + 10) == "docker"
    assert q.select(CLOCK.work - 100) is None
    with pytest.raises(ValueError):
        q.begin("wave", START + 10)
    for j in f.LIMIT:
        with pytest.raises(ValueError):
            q.window(j, CLOCK.work - 10)
    assert f.poll_delay(0.5, 10) == 0.5
    assert f.poll_delay(10, 0.25) == 0.25
    assert f.poll_delay(100, 200, step_left=0.1) == 0.1
    for left in [0, -1]:
        with pytest.raises(ValueError):
            f.poll_delay(100, 200, step_left=left)


@pytest.mark.parametrize("job", f.MODULES)
def test_independent_proof(job):
    module = __import__("scripts.mi210_" + f.MODULES[job], fromlist=["SHA"])
    driver = hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
    cutoff = queue().window(job, START)
    proof = dict(
        job=job,
        child="child",
        wheel=module.SHA,
        driver=driver,
        start=START,
        cutoff=cutoff,
        scope="standalone",
    )

    def check(record, now=START):
        probe.admit(record, "child", job, cutoff, now, module.SHA, driver)

    check(proof)
    for change in [
        dict(scope="primary"),
        dict(child="old"),
        dict(start=START - 1),
        dict(wheel="wrong"),
        dict(driver="wrong"),
        dict(cutoff=cutoff + 1),
        dict(job="other"),
    ]:
        with pytest.raises(ValueError):
            check({**proof, **change})
    with pytest.raises(ValueError):
        check(proof, cutoff - f.RESERVE - 30)


def test_profile_repeats_require_matching_tokens_not_logprobs():
    from scripts.mi210_profiles import compare_repeats

    def arm(token, logprob):
        names = {"decode", "left", "right", *(f"chunk-{i}" for i in range(7))}
        return {
            name: {
                "prompt_token_ids": [1, 2],
                "token_ids": [token] * (1 if name.startswith("chunk-") else 16),
                "logprobs": [logprob] * (1 if name.startswith("chunk-") else 16),
            }
            for name in names
        }

    same = {
        "0-default": arm(3, 0.1),
        "1-default": arm(3, 0.1),
        "0-untuned": arm(3, 0.2),
        "1-untuned": arm(3, 0.2),
    }
    assert compare_repeats(same) == []
    different_logprob = {
        k: arm(3, v["decode"]["logprobs"][0] + 0.01) for k, v in same.items() if k.startswith("1-")
    }
    assert compare_repeats({**same, **different_logprob})
    different_token = {
        k: arm(4, v["decode"]["logprobs"][0]) if k == "1-untuned" else v for k, v in same.items()
    }
    assert compare_repeats(different_token)
