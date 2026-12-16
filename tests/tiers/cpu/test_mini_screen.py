"""Fast screening is diagnostic. Only independent reruns count for the finalist."""
import argparse
from copy import deepcopy
import json
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import pytest

from cdna2 import dspark
from cdna2.io import digest, read, save
from scripts import dspark_device, dspark_fake, mini_screen as screen
from scripts.mi210 import native


def fixed():
    return {k: dict(name=k, needs=[], argv=["--proof-v2"] if k in ("smoke", "eager", "graph") else [])
            for k in dspark_device.PREREQUISITES}


def test_screen_only_and_full_keep_the_same_controls():
    original = fixed()
    short = native.profile(original, graph_only=True, fast_screen=True)
    full = native.profile(original, graph_only=True, fast_screen=True, validate_best=True)
    assert list(short) == [*screen.EARLY, screen.SCREEN] == list(full)[:10]
    assert len(full) == 32 and all(full[k] == job for k, job in original.items())
    assert "intuit" not in json.dumps(full).lower() and screen.locks() == {"original": dspark.draft_lock()}
    assert screen.leg({}, "original") == ("dspark", {})
    with pytest.raises(ValueError):
        screen.leg({}, "intuit")
    assert full[screen.SCREEN]["needs"] == list(screen.EARLY)
    for name, (repeats, n) in screen.FINALS.items():
        assert full[name]["screen"] == dict(repeats=repeats, concurrency=n)
        assert full[name]["needs"] == list(full)[:list(full).index(name)]
        assert original.keys() <= set(full[name]["needs"])
    assert list(full)[23:] == ["profile-dspark", *screen.ROUTES, "profile-ordinary", *native.ROTATIONS]
    for k, n in screen.ROUTES.items():
        assert set(full[k]["needs"]) == {*original, screen.SCREEN, f"mini-final-r3-c{n}"}
    assert full["mini-final-r5-c2"]["seconds"] == 3600
    baseline = native.profile(original, graph_only=True)
    for name in native.PROFILES:
        assert baseline[name]["seconds"] == 1800
        assert full[name] == dict(baseline[name], seconds=1200)
    original["register"]["needs"] = ["smoke"]
    with pytest.raises(ValueError, match="early prerequisite"):
        native.profile(original, graph_only=True, fast_screen=True)


@pytest.mark.parametrize("args", [(False, False, True, False), (True, True, True, False), (True, False, False, True)])
def test_incompatible_plans_rejected(args):
    opts = argparse.Namespace(**dict(zip(("graph_only", "intuit", "fast_screen", "validate_best"), args)))
    with pytest.raises(SystemExit):
        native.screen_options(argparse.ArgumentParser(), opts)
    with pytest.raises(ValueError):
        native.profile(fixed(), **vars(opts))


def test_screen_reserves_shutdown_inside_eight_hours():
    native.check_window(dict(authorised_at=100, work=100 + 405*60))
    for duration in (0, 405*60+1, 480*60):
        with pytest.raises(ValueError):
            native.check_window(dict(authorised_at=100, work=100+duration))


@pytest.mark.parametrize("clients", [1, 2])
def test_route_captures_require_matching_outputs_and_all_visits(clients):
    w = str(8*clients)
    visits = {f"{w}/{i}": {} for i in range(48)}
    result = dict(clients=clients, repeats=3, reference="match", start="fresh", proof=dict(version=3, requests=47),
                  routes=dict(calls={w: 10}, excluded={}, by_visit=visits, grouped={}))
    detail = screen.route_summary(result, clients, "match")
    assert detail["route_calls"] == {w: 10} and "batches" not in detail
    with pytest.raises(ValueError):
        screen.route_summary(result, clients, "wrong")
    with pytest.raises(ValueError):
        screen.route_summary(dict(result, batches=[]), clients, "match")
    visits.popitem()
    with pytest.raises(ValueError):
        screen.route_summary(result, clients, "match")


def test_refusals_only_allowed_for_optional_tail():
    jobs = native.profile(fixed(), graph_only=True, fast_screen=True, validate_best=True)
    state = {name: dict(state="pass", code=0) for name in jobs}
    for name in native.OPTIONAL:
        state[name] = dict(state="refused")
    native.check_completion(jobs, state, True)
    for name in list(jobs)[:23]:
        with pytest.raises(ValueError):
            native.check_completion(jobs, {**state, name: dict(state="refused")}, True)
    with pytest.raises(ValueError):
        native.check_completion(jobs, {**state, "rotate-8": dict(state="failed")}, True)


def test_no_finalist_without_original_proof(tmp_path):
    lock = dspark.draft_lock("original")
    state = {k: dict(state="pass", code=0, detail={}) for k in screen.EARLY}
    save(tmp_path / "status.json", state)
    with patch.object(dspark_device, "verify_reasoning", return_value="checked"):
        winner, early = screen.gates(tmp_path, screen.SCREEN, "site", lock)
        assert winner is None and set(early) == {"early", "reasoning"}
        with pytest.raises(ValueError, match="Blocked by"):
            screen.gates(tmp_path, next(iter(screen.FINALS)), "site", lock)
        state["witness"]["code"] = 1
        save(tmp_path / "status.json", state)
        with pytest.raises(ValueError, match="Blocked by witness"):
            screen.gates(tmp_path, screen.SCREEN, "site", lock)


@pytest.mark.parametrize("fastest", screen.ARMS)
def test_selection_excludes_held_out_and_must_beat_both_controls(fastest):
    # Trimmed four would win by a large margin if the held-out examples counted.
    legs = []
    for arm, index in screen.SCREEN_ORDER:
        t = 7 if arm == fastest != "original" else 9
        if arm == "original":
            t = 10 if index == 0 else 8
        batches = [dict(workload="dev", total_s=t), dict(workload="held", total_s=0.01 if arm == "trim4" else 10)]
        legs.append(dict(arm=arm, batches=batches))
    selected, gains = screen.choose(legs, {"dev"})
    assert selected == fastest
    assert (min(gains["trim4"]) > 1) == (fastest == "trim4")
    name = next(iter(screen.FINALS))
    assert [a for a, _ in screen.order(name, fastest)].count(fastest) == 2


@pytest.mark.parametrize("fault", ["ids", "fallback", "warmup", "truncated"])
def test_screen_refuses_bad_stream_or_proof(tmp_path, fault):
    with pytest.raises(ValueError):
        screen.simulate(tmp_path / "s", dspark_fake.synthetic(), driver=dspark_fake.Fake(fault))


def test_screen_recheck_rejects_draft_substitution(tmp_path):
    root = tmp_path / "case"
    report = screen.simulate(root, dspark_fake.synthetic())
    assert report["selected"] == "original" and report["qualified"] is False
    assert len(set(report["starts"])) == 5
    save(root / "original/dspark-0/draft-checkpoint.json", dspark.draft_lock("intuit"))
    with pytest.raises(ValueError, match="Unexpected draft override"):
        screen.measure(root, read(root / "plan.json"))


@pytest.mark.parametrize("name,arm", list(zip(screen.FINALS, (*screen.ARMS, "original"), strict=True)))
def test_paired_finalist_branches(tmp_path, name, arm):
    cases = dspark_fake.synthetic()
    report = screen.simulate(tmp_path / name, cases, name, arm)
    repeats, n = screen.FINALS[name]
    assert report["summary"]["paired_requests"] == 2 * repeats * len(cases)
    assert report["summary"]["paired_batches"] == 2 * repeats * len(cases) // n
    assert report["summary"]["control"] == ("none" if arm == "original" else "original")
    assert report["selected"] == arm and not report["qualified"]


def test_result_needs_fresh_matching_comparisons():
    reports, state = {}, {}
    for name, (repeats, clients) in screen.JOBS.items():
        winner = None if name == screen.SCREEN else "direct4"
        starts = [digest([name, *row]) for row in screen.order(name, winner)]
        data = dict(job=name, source="synthetic", selected="direct4", diagnostic=True, qualified=False)
        if winner:
            data.update(control="original", paired_requests=24*repeats, paired_batches=24*repeats//clients)
        reports[name] = data
        state[name] = dict(state="pass", code=0, detail=dict(starts=starts, answers_sha256=digest("ok"),
                                                             summary_sha256=digest(data)))
    with pytest.raises(ValueError):
        screen.combine(reports, state, True)
    assert screen.combine(reports, state, True, source="synthetic")["starts"] == 25
    just_screen = {screen.SCREEN: reports[screen.SCREEN]}
    assert not screen.combine(just_screen, state, False, source="synthetic")["validation_complete"]
    with pytest.raises(ValueError):
        screen.combine(just_screen, state, True, source="synthetic")
    for key in ("starts", "answers_sha256", "summary_sha256"):
        changed = deepcopy(state)
        detail = changed[next(iter(screen.FINALS))]["detail"]
        if key == "starts":
            detail[key][0] = state[screen.SCREEN]["detail"]["starts"][0]
        else:
            detail[key] = digest("other")
        with pytest.raises(ValueError):
            screen.combine(reports, changed, True, source="synthetic")


def test_report_requires_device_summary_for_this_plan(tmp_path):
    name = screen.SCREEN
    plan = dict(native_plan=digest("new"), jobs=[dict(name=k) for k in (*screen.EARLY, name)],
                fast_screen=dict(validate_best=False))
    r = SimpleNamespace(exporter=SimpleNamespace(verify=lambda path: {"members": 2}))
    report = dict(job=name, source="device", diagnostic=True, qualified=False, selected="original")
    detail = dict(starts=[digest(i) for i in range(5)], answers_sha256=digest("answers"),
                  native_plan=plan["native_plan"])
    state = {k: dict(state="pass", code=0) for k in screen.EARLY}
    state[name] = dict(state="pass", code=0, detail=detail)

    def check():
        detail["summary_sha256"] = digest(report)
        path = tmp_path / "export.zip"
        with ZipFile(path, "w") as archive:
            archive.writestr("status.json", json.dumps(state))
            archive.writestr(name + "/result.json", json.dumps(report))
        return native.report_screen(r, path, plan)

    assert check()["validation_complete"] is False
    report["source"] = "synthetic"
    with pytest.raises(ValueError):
        check()
    report["source"] = "device"
    detail["native_plan"] = digest("old")
    with pytest.raises(ValueError):
        check()
