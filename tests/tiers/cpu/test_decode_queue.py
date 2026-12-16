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
                jobs=[dict(name=k, needs=[], seconds=60) for k in (*fixed, *queue.prefetch.PREFETCH)])
    native = {k: dict(name=k, needs=fixed[-3:]) for k in queue.PROFILES}
    return base, native


def test_seven_only_after_fixed_gates():
    base, native = plans()
    focused = queue.schedule(base, native, True)
    full = queue.schedule(base, native, False)
    assert list(full.items())[:27] == list(focused.items()) and len(full) == 37
    assert list(focused)[19:] == list(jobs.NAMES)
    assert list(full)[19:26] == [*jobs.ROUTES, jobs.VERIFY, *jobs.TRIALS, *jobs.LOADERS]
    assert list(full)[26] == "loop-down"
    controller = focused[jobs.loop.JOB]
    assert controller["seconds"] == 600 and controller["expert_decode"]["cases"] == 16
    assert controller["expert_decode"]["widths"] == [1, 2, 8, 16]
    assert list(full)[33:] == [jobs.SENSITIVITY, *queue.ROTATIONS] and jobs.SENSITIVITY not in focused
    assert full[jobs.SENSITIVITY]["expert_decode"]["selector"] is False
    assert list(full)[27:31] == list(queue.prefetch.PREFETCH)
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


def controller_data():
    loop = jobs.loop
    cases = []
    for width, streams, rotate in loop.CASES:
        launches, samples = {}, {}
        for i, arm in enumerate(loop.arms(width)):
            grid, constants, options = loop.spec(arm, streams, width)
            code = dict(name="_loop_down" if arm in loop.SHORTLIST else "_grouped_linear_kernel",
                        assembly_sha256=digest([arm, width]), text_sha256=digest(arm))
            launches[arm] = dict(grid=list(grid), constants=constants, options=options, code=code)
            samples[arm] = [1.0 + i, 2.0 + i]*10
        cases.append(dict(width=width, streams=streams, rotate=rotate, launches=launches,
                          calls=12, words_per_check=12*streams*width*64, samples_us=samples,
                          ratios=jobs.loop_down_device.comparisons(samples)))
    return dict(devices=[dict(name="MI210", arch="gfx90a", supported=True)], vllm=runtime()["vllm"],
                site="fixture", source=loop.KERNEL_SHA256, revision=models()[MINI]["revision"], triton="3.9.0",
                component_only=True, qualifies=False, cases=cases, weights_sha256=loop.WEIGHTS_SHA256, complete=True)


def test_loop_receipt_and_rejections(tmp_path):
    data = controller_data()
    save(tmp_path / "device/controller/summary.json", data)
    result = jobs.verify(jobs.loop.JOB, tmp_path, "fixture")
    assert result["checks"] == 16 and result["summary_sha256"] == digest(data)
    assert result["comparisons"][0]["median_us"]["control"] == 1.5
    assert "tuned" in result["comparisons"][-1]["ratios"]
    for mutate in (
        lambda x: x.update(weights_sha256=digest("wrong")),
        lambda x: x.update(source=digest("wrong")),
        lambda x: x.update(complete=False),
        lambda x: x["cases"].pop(),
        lambda x: x["cases"][0].update(rotate=True),
        lambda x: x["cases"][0]["launches"]["control"]["grid"].pop(),
        lambda x: x["cases"][1]["launches"]["pipe128"]["code"].update(text_sha256=digest("new")),
        lambda x: x["cases"][2]["samples_us"]["ahead128"].pop(),
        lambda x: x["cases"][3]["ratios"]["control"]["pipe128"].update(reverse=8),
        lambda x: x["cases"][4]["launches"].pop("tuned"),
    ):
        bad = deepcopy(data)
        mutate(bad)
        with pytest.raises(ValueError):
            jobs.loop_summary(bad, "fixture")


def test_report_binds_plan_and_rejects_incomplete_pairs():
    base, native = plans()
    profile = queue.schedule(base, native, True)
    plan = dict(jobs=list(profile.values()), queued=list(jobs.NAMES), fixed={}, native_plan=digest("trial"))
    state = {name: dict(state="pass", code=0, detail=dict(native_plan=plan["native_plan"]))
             for name in profile}
    for name in jobs.NAMES:
        trial = dict(clients=jobs.TRIALS[name], selected={}, requests=0) if name in jobs.TRIALS else {}
        if name == jobs.loop.JOB:
            trial = jobs.loop_summary(controller_data(), "fixture")
        state[name]["detail"].update(**trial, report_sha256=digest(trial))
    trial = "expert-dspark-c1"
    assert queue.report(plan, state)["measurements"][trial]["outcome"] == "no eligible kernel"
    assert queue.report(plan, state)["measurements"][jobs.loop.JOB]["checks"] == 16
    partial = jobs.loop_summary(controller_data(), "fixture")
    partial["comparisons"].pop()
    changed = deepcopy(state)
    changed[jobs.loop.JOB]["detail"].update(**partial, report_sha256=digest(partial))
    with pytest.raises(ValueError):
        queue.report(plan, changed)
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


def test_predictive_pair_budget_and_blocked_dependency():
    first, second = queue.prefetch.PREDICTION
    profile = {name: dict(name=name, seconds=3300) for name in (first, second)}
    decide = queue.pair_admission(lambda *_: "ready", profile)
    assert decide(profile[first], {}, 10, 6790, 90) == "refused"
    assert decide(profile[first], {}, 10, 6791, 90) == "ready"
    assert decide(profile[second], {}, 10, 3401, 90) == "ready"
    assert queue.pair_admission(lambda *_: "blocked", profile)(profile[first], {}, 10, 6790, 90) == "blocked"


def test_seven_hour_queue_preserves_core_and_only_adds_bounded_diagnostics():
    base, native = plans()
    full = queue.schedule(base, native, False)
    seven = queue.schedule(base, native, False, True)
    assert list(seven.items())[:27] == list(full.items())[:27]
    assert list(seven)[27:] == [
        "startup-audit", jobs.SENSITIVITY, "rotate-8", "rotate-16", "rotate-1",
        "prefetch-512", "prefetch-256", "weight-recheck"]
    assert all(seven[k] == full[k] for k in seven if k not in jobs.HOST)
    assert all(seven[k]["expert_decode"]["host_only"] for k in jobs.HOST)
    assert seven["weight-recheck"]["expert_decode"]["readers"] == [1, 8, 8, 1]
    with pytest.raises(ValueError):
        queue.schedule(base, native, True, True)


def test_seven_hour_strict_pair_cutoff_and_useful_shorter_fallback():
    from scripts.mi210.decode_forecast import replay

    base, native = plans()
    first, second = queue.prefetch.COMPONENTS
    for job in base["jobs"]:
        if job["name"] in (first, second):
            job.update(seconds=900, needs=[] if job["name"] == first else [first])
    seven = queue.schedule(base, native, False, True)
    cost = dict.fromkeys(seven, 20)

    def decide(job, state, now, cutoff, margin):
        if any(state[k]["state"] != "pass" for k in job["needs"]):
            return "blocked"
        return "ready" if now + job["seconds"] + margin < cutoff else "refused"

    def run(remaining):
        cost[jobs.SENSITIVITY] = 1500
        start = sum(cost[k] for k in list(seven)[:32])
        return replay(list(seven.values()), cost, queue.pair_admission(decide, seven),
                      0, start + remaining, guard=True)

    late = run(1980)
    assert late["states"][first]["state"] == "refused" and late["states"][second]["state"] == "blocked"
    assert late["states"]["weight-recheck"]["state"] == "pass"
    assert all(run(1981)["states"][k]["state"] == "pass" for k in (first, second))


def test_sensitivity_device_delegates_replay_and_restores_generator(monkeypatch):
    from scripts import mini_sensitivity_device as runner

    pattern, ids = next(runner.representative(8, "nvfp4"))
    original = runner.device.routes

    def check(torch, ns, bank, width, key, nv):
        assert runner.device.routes(width, key) == ids
        assert runner.device.routes(width, "skew", 22) == original(width, "skew", 22)
        raise RuntimeError("cancel")

    monkeypatch.setattr(runner.device, "measure", check)
    with pytest.raises(RuntimeError, match="cancel"):
        runner.measure(None, None, None, 8, pattern, True, ids)
    assert runner.device.routes is original


def test_offline_decision_timing_and_failure_costs():
    from scripts.mi210.decode_forecast import EXPERT, FINAL, replay

    names = [f"gate-{i}" for i in range(19)] + [*EXPERT, "independent"]
    jobs_in = [dict(name=k, seconds=100, needs=[names[0]] if k in EXPERT else []) for k in names]
    cost = dict.fromkeys(names, 55)

    def disposition(job, states, now, cap, margin):
        if any(states[k]["state"] != "pass" for k in job["needs"]):
            return "blocked"
        return "ready" if now + job["seconds"] + margin < cap else "refused"

    won = replay(jobs_in, cost, disposition, 300, 2000)
    assert won["decision_s"] == 300 + 21*55 and won["total_s"] == 300 + 22*55 + FINAL
    assert won["expert_pairs"] == [72, 72]
    lost = replay(jobs_in, cost, disposition, 300, 2000, empty=True)
    assert lost["expert_pairs"] == [0, 0] and lost["decision_s"] == 300 + 19*55 + 60
    failure = replay(jobs_in, cost, disposition, 300, 2000, failure=(names[0], "timeout"))
    assert failure["decision_s"] is None and failure["omitted"][EXPERT[1]] == "blocked"
    assert failure["end_s"] == 400 + 19*55 and failure["states"]["independent"]["state"] == "pass"
    late = replay(jobs_in, cost, disposition, 300, 490)
    assert late["admitted"] == 0 and late["omitted"][names[0]] == "refused"


def test_controller_window_includes_full_timeout_and_margin():
    from scripts.mi210.decode_forecast import LOOP, replay

    profile = list(queue.schedule(*plans(), focused=True).values())
    costs = {j["name"]: j["seconds"] for j in profile}
    costs[LOOP] = 300
    start = sum(costs.values()) - costs[LOOP]

    def decide(job, states, now, cutoff, margin):
        return "ready" if now + job["seconds"] + margin < cutoff else "refused"

    limit = start + 600 + 90
    assert replay(profile, costs, decide, 0, limit)["omitted"] == {LOOP: "refused"}
    result = replay(profile, costs, decide, 0, limit + 1)
    assert result["controller_s"] == start + 300 and result["minimum_work_s"] == limit + 1
