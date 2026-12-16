"""The grouped decode queue is independent of speculative width selection."""
from copy import deepcopy
import pytest

from cdna2.io import digest, save
from cdna2.models import MINI, models
from cdna2.runtime import runtime
from scripts.mi210 import decode_jobs as jobs, decode_queue as queue


def plans():
    fixed = ["runtime_cpu", "register", "reasoning", "reasoning-zero",
             *(f"gate{i}" for i in range(12)), "smoke", "eager", "graph"]
    base = dict(session="separate-prefetch", graph_only=True, reserve64_zero=True, execution_authorized=False,
                jobs=[dict(name=k, needs=[]) for k in (*fixed, *queue.prefetch.PREFETCH)])
    native = {k: dict(name=k, needs=fixed[-3:]) for k in queue.PROFILES}
    return base, native


def test_seven_only_after_fixed_gates():
    base, native = plans()
    focused = queue.schedule(base, native, True)
    full = queue.schedule(base, native, False)
    assert list(full.items())[:26] == list(focused.items()) and len(full) == 35
    assert list(focused)[19:] == list(jobs.NAMES)
    assert list(full)[26:30] == list(queue.prefetch.PREFETCH)
    assert set(full).isdisjoint({"mini-screen", "rotate-5", "rotate-10"})
    for name in jobs.NAMES:
        spec = full[name]
        assert spec["argv"][-1] == name
        assert "reasoning-zero" not in spec["needs"]
        assert set(spec["needs"]) >= set(list(full)[:19]) - {"reasoning-zero"}
        assert not set(spec["needs"]).intersection(jobs.LOADERS)
        assert spec["expert_decode"].get("proposals", 7) == 7
        if name in jobs.TRIALS:
            assert set(spec["needs"][18:]) == {*jobs.ROUTES, jobs.VERIFY}
        else:
            assert len(spec["needs"]) == 18
    with pytest.raises(ValueError):
        queue.schedule(dict(base, fast_screen={}), native, False)


def loader_data(mode):
    def binary(label, name):
        return dict(mode=label, name=name, denorm=3, binary_sha256=digest(label), assembly_sha256=digest(name))

    arms = ("control", mode)
    operands = {k: dict(dispatch=binary(k, "_decode"), exact_words=131072, sha256=digest("words")) for k in arms}
    checks, timings = [], []
    for fmt in jobs.FORMATS:
        for proj in ("w13", "w2"):
            for n in (8, 64, 128):
                for pattern in (jobs.PATTERNS[:1] if n == 8 else jobs.PATTERNS):
                    selected = mode if n > 8 and fmt == "nvfp4" else "control"
                    launches = {}
                    for arm in {"control", selected}:
                        constants, options = jobs.loader.parameters(arm, 8 if proj == "w13" else 1, fmt == "nvfp4", n)
                        launches[arm] = dict(**binary(arm, "_grouped_mm_" + arm), constants=constants, options=options,
                                             exact_words=n*2304, output_sha256=digest("out"), text_sha256=digest(arm),
                                             grid=[n, 72])
                    check = dict(projection=proj, format=fmt, requested=mode, selected=selected, rows=n,
                                 pattern=pattern, addresses_mod16=[0]*10, launches=launches)
                    checks.append(check)
                    samples = {k: [1.0 if k == "control" else 0.9]*20 for k in launches}
                    timings.append(dict(deepcopy(check), timing=jobs.statistics(samples)))
    return dict(devices=[dict(name="MI210", arch="gfx90a", supported=True)], vllm=runtime()["vllm"],
                revision=models()[MINI]["revision"], site="fixture", source_sha256=jobs.loader.PIN, seed=8411,
                triton="3.9.0", component_only=True, qualifies=False, capture=False, operands=operands,
                checks=checks, timings=timings)


@pytest.mark.parametrize("mode", list(jobs.LOADERS.values()))
def test_recheck_each_loader_including_controls(mode):
    data = loader_data(mode)
    summary = jobs.loader_summary(data, mode, "fixture")
    assert len(summary["comparisons"]) == 12 and summary["checks"] == 28
    for mutate in (
        lambda x: x["checks"].pop(),
        lambda x: x["timings"][1]["timing"]["samples_ms"][mode].pop(),
        lambda x: x["checks"][1].update(selected="control"),
        lambda x: x["operands"][mode].update(sha256=digest("bad")),
        lambda x: x["devices"][0].update(name="synthetic MI210"),
        lambda x: x.update(capture=True),
        lambda x: x["timings"][1]["launches"][mode].update(output_sha256=digest("bad")),
    ):
        bad = deepcopy(data)
        mutate(bad)
        with pytest.raises(ValueError):
            jobs.loader_summary(bad, mode, "fixture")


def test_no_survivor_never_launches_or_reports_a_rate(tmp_path, monkeypatch):
    selection = {"table": {"linear": {}, "expert": {}}}
    monkeypatch.setattr(jobs, "choose", lambda *args: (selection, {}))
    result = jobs.application(tmp_path, "site", 1, run=True)
    assert result["requests"] == 0 and not result["selected"] and "decode_tps" not in result
    assert jobs.application(tmp_path, "site", 1) == result
    save(tmp_path / "selection.json", {})
    with pytest.raises(ValueError):
        jobs.application(tmp_path, "site", 1)


def test_report_binds_plan_and_rejects_incomplete_pairs():
    base, native = plans()
    profile = queue.schedule(base, native, True)
    plan = dict(jobs=list(profile.values()), queued=list(jobs.NAMES), fixed={}, native_plan=digest("trial"))
    state = {name: dict(state="pass", code=0, detail=dict(native_plan=plan["native_plan"]))
             for name in profile}
    for name in jobs.NAMES:
        trial = dict(clients=jobs.TRIALS[name], selected={}, requests=0) if name in jobs.TRIALS else {}
        state[name]["detail"].update(**trial, report_sha256=digest(trial))
    trial = "expert-dspark-c1"
    assert queue.report(plan, state)["measurements"][trial]["outcome"] == "no eligible kernel"
    for name in ("expert-routes-c1", jobs.VERIFY):
        with pytest.raises(ValueError):
            queue.report(plan, dict(state, **{name: {"state": "timeout"}}))
    with pytest.raises(ValueError):
        queue.report(dict(plan, native_plan=digest("wrong")), state)
    state[trial]["detail"]["requests"] = 72
    with pytest.raises(ValueError):
        queue.report(plan, state)
    bad = dict(clients=1, requests=71, selected={"8/nvfp4": {"thin": True}}, decode_tps=[50, 60])
    state[trial]["detail"].update(**bad, report_sha256=digest(bad))
    with pytest.raises(ValueError):
        queue.report(plan, state)
