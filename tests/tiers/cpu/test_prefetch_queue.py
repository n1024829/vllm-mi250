"""The next-session controller must preserve the fixed controls and cannot promote a mock run."""

from types import SimpleNamespace as NS

import pytest

from cdna2.io import digest, read, save
from cdna2.verifier_dispatch import _active
from scripts.mi210 import prefetch_jobs as jobs, prefetch_queue as queue
from scripts.prefetch_predictive import DISPATCH, TABLE, adapt


def catalogue():
    for n in (512, 256):
        block = ["plan_" + str(128 + (8 * n - 128) // 16)]
        for fmt in ("nv", "mx"):

            def keys(v):
                return (block if v.startswith("pair") else []) + [
                    fmt + projection + "_" + v for projection in ("13", "2")
                ]

            for src in ("single_lut_s1", "pair_int_s1", "pair_lut_s1"):
                for dst in (
                    "pair_int_next",
                    "pair_int_s1",
                    "pair_lut_s1",
                    "pair_lut_next",
                    "single_int_next",
                ):
                    yield dict(
                        kind="expert",
                        id=fmt + str(n) + src + dst,
                        tokens=n,
                        fmt=fmt,
                        control=keys(src),
                        candidate=keys(dst),
                    )


def test_queue_prioritises_shared_backend_after_unchanged_gates():
    fixed = {"reasoning": {}, "reasoning-zero": {"needs": ["reasoning"]},
             "eager": {}, "graph": {"needs": ["eager"]}}
    prefix = {**fixed, "profile": {"needs": ["graph"]}}
    cases = list(catalogue())
    result = queue.schedule(fixed, cases, prefix)
    assert list(result) == [*fixed, "prefetch-512", "prefetch-256", "predict-dspark-c1", "predict-dspark-c2", "profile"]
    assert all(result[k] == prefix[k] for k in prefix)
    assert result["prefetch-512"]["needs"] == ["reasoning", "eager", "graph"]
    assert result["predict-dspark-c2"]["needs"] == [
        "reasoning",
        "eager",
        "graph",
        "prefetch-512",
        "prefetch-256",
        "predict-dspark-c1",
    ]
    for name in jobs.COMPONENTS:
        assert len(result[name]["prefetch"]["ids"]) == 9
    with pytest.raises(ValueError, match="ambiguous"):
        queue.schedule(fixed, cases + [cases[0]], prefix)
    with pytest.raises(ValueError, match="Missing"):
        queue.schedule(fixed, [], prefix)


def test_move_screen_without_changing_validation_dependencies():
    early = {"register": {}, "reasoning": {"needs": ["register"]}}
    late = {"smoke": {}, "eager": {"needs": ["smoke"]}, "graph": {"needs": ["eager"]}}
    fixed = {**early, **late}
    screen = {"mini-screen": {"needs": list(early)}}
    finals = {"mini-final-r3-c1": {"needs": [*fixed, *screen]}}
    original = {**early, **screen, **late, **finals}
    cases = list(catalogue())
    result = queue.schedule(fixed, cases, original)
    assert list(result) == [*fixed, *queue.PREFETCH, *screen, *finals]
    assert all(result[k] == job for k, job in original.items())
    assert queue.schedule(fixed, cases) == {k: result[k] for k in [*fixed, *queue.PREFETCH]}
    with pytest.raises(ValueError, match="Duplicate"):
        queue.schedule(fixed, cases, result)
    with pytest.raises(ValueError, match="Unscheduled prerequisite"):
        queue.schedule(fixed, cases, {**early, **finals, **screen, **late})
    with pytest.raises(ValueError, match="Changed prerequisite"):
        queue.schedule(fixed, cases, dict(original, graph={}))


def test_report_new_jobs_when_tail_was_refused():
    fixed = {"graph": {"needs": []}, "reasoning-zero": {"needs": []}}
    original = {**fixed, "mini-screen": {"needs": ["graph"]}}
    profile = queue.schedule(fixed, list(catalogue()), original)
    plan = dict(jobs=[dict(j, name=k) for k, j in profile.items()],
                queued=list(queue.PREFETCH), native_plan="bound")
    state = {k: dict(state="pass", code=0, detail=dict(native_plan="bound")) for k in profile}
    state["mini-screen"] = dict(state="refused")
    result = queue.backend_report(plan, state)
    assert result["job_states"]["mini-screen"] == "refused" and "screen" not in result
    assert list(result["prefetch"]) == plan["queued"]
    with pytest.raises(ValueError, match="Wrong receipt"):
        queue.backend_report(plan, dict(state, **{"predict-dspark-c1": dict(
            state="pass", code=0, detail=dict(native_plan="different"))}))
    with pytest.raises(ValueError, match="Missing prerequisite"):
        queue.backend_report(plan, dict(state, graph=dict(state="failed")))
    with pytest.raises(ValueError, match="Unfinished job"):
        queue.backend_report(plan, dict(state, **{"mini-screen": dict(state="running")}))


@pytest.fixture
def repair(tmp_path):
    cfg = dict(tag=tmp_path.name, native_plan=digest("current"), work=20000)
    names = ["graph", *queue.PREFETCH, "mini-screen", "mini-final-r3-c1", "mini-final-r3-c2",
             "mini-final-r5-c1", "mini-final-r5-c2", "profile-dspark"]
    jobs_by_name = {key: dict(name=key, seconds=900) for key in names}
    state = {"prefetch-512": dict(state="failed", code=1)}
    request = dict(tag=tmp_path.name, native_plan=cfg["native_plan"], failed_job="prefetch-512",
                   required_seconds=9600, cpu_report_sha256=digest("cpu"), replacement_sha256=digest("fix"))
    decide = queue.repair_boundary(lambda job, *_: job.get("original", "ready"), tmp_path, cfg, jobs_by_name)

    def run(name="mini-screen", now=0, original="ready"):
        return decide(dict(jobs_by_name[name], original=original), state, now, cfg["work"], 90)

    return run, state, request


def test_verified_repair_only_defers_new_repeat_work(repair, tmp_path):
    run, state, request = repair
    assert run() == "ready"
    save(tmp_path / queue.REQUEST, request)
    assert run("predict-dspark-c2") == "ready"
    assert run(original="blocked") == "blocked"
    assert run(now=10400) == "ready"  # Strict cutoff, no room for this repair.
    assert run(now=10399) == "refused"
    assert read(tmp_path / queue.HANDOFF)["request_sha256"] == digest(request)
    assert run("profile-dspark", now=10410) == "refused"
    assert run(original="blocked") == "blocked"
    assert state == {"prefetch-512": {"state": "failed", "code": 1}}


def test_repair_waits_for_started_validation(repair, tmp_path):
    run, state, request = repair
    save(tmp_path / queue.REQUEST, request)
    state["prefetch-512"]["state"] = "timeout"
    for name in ("mini-final-r3-c2", "mini-final-r5-c1", "mini-final-r5-c2"):
        assert run(name) == "ready"
    assert run("profile-dspark") == "refused"


@pytest.mark.parametrize("change", [
    dict(tag="earlier"), dict(native_plan=digest("previous")), dict(failed_job="unknown"),
    dict(cpu_report_sha256=None), dict(replacement_sha256=""), dict(required_seconds=True),
    dict(required_seconds=990), dict(required_seconds=20000), dict(extra=True),
])
def test_bad_handoff_preserves_queue(repair, tmp_path, change):
    run, _, request = repair
    save(tmp_path / queue.REQUEST, dict(request, **change))
    assert run() == "ready" and not (tmp_path / queue.HANDOFF).exists()


def test_no_repair_for_missing_failure_or_corrupt_request(repair, tmp_path):
    run, state, request = repair
    (tmp_path / queue.REQUEST).write_text("{")
    assert run() == "ready"
    save(tmp_path / queue.REQUEST, request)
    for outcome in ("pass", "running", "blocked", "refused"):
        state["prefetch-512"]["state"] = outcome
        assert run() == "ready"
    assert not (tmp_path / queue.HANDOFF).exists()


def test_predictive_is_a_hint(parity):
    src = adapt(parity)
    assert set(src) == {"moe.py", "loop.py", "ops/cdna2.py"}
    moe = src["moe.py"].split("class Cdna2MoE", 1)[1]
    assert moe.index("before_gate(") < moe.index("logits =") < moe.index("ids = torch.argsort")
    assert moe.index("copy_(ids[:, :2])") < moe.index("routing = moe_align_block_size(")
    assert "logits.gather(1, ids)" in moe and "pairs = project(x," in moe
    assert "w13_weight_scale.view(torch.uint8)" in src["ops/cdna2.py"]
    assert len(TABLE["predictive"]) == 24


@pytest.mark.parametrize("tokens", [8, 16])
def test_prediction_requires_target_and_prior_pass(tokens):
    calls = []

    class Launch:
        def __getitem__(self, grid):
            def run(*args, **kw):
                calls.append((grid, kw["PICKS"]))

            return run

    ns = dict(torch=NS(uint8="u8"), _touch_w13=Launch())
    exec(DISPATCH.replace("TABLE_VALUE", repr(TABLE)), ns)
    dispatch = ns["verifier_launches"]
    moe = NS(
        _predict_enabled=True,
        _prior=None,
        _touch=None,
        experts=NS(w13_weight=None, w13_weight_scale=NS(view=lambda dtype: None)),
        routing_captures=[NS(layer_id=i) for i in (6, 18, 30)],
    )
    assert not dispatch.before_gate(moe, tokens, 1)
    handle = _active.set(tokens)
    try:
        assert not dispatch.before_gate(moe, 512, 1)
        assert dispatch.before_gate(moe, tokens, 0)
        assert not calls
        assert dispatch.before_gate(moe, tokens, 1)
        assert not dispatch.before_gate(moe, tokens, 2)
        assert calls == [((tokens * 2, 72), tokens * 2)] * 2
        assert dispatch.seen == {"predictive/w13-18", "predictive/w13-30"}
    finally:
        _active.reset(handle)


def test_invalid_component_never_counts():
    job = dict(id=11)
    evidence = dict(
        job=job,
        device="AMD Instinct MI210",
        triton="3.9.0",
        component_only=True,
        bitwise=True,
        samples_ms=dict(control=[2.0] * 12, candidate=[1.0] * 12),
        medians_ms=dict(control=2, candidate=1),
    )
    assert jobs.check_component(job, evidence)["paired_ratio"] == 0.5
    with pytest.raises(ValueError):
        jobs.check_component(job, dict(evidence, bitwise=False))
    evidence["samples_ms"]["candidate"][0] = float("nan")
    with pytest.raises(ValueError):
        jobs.check_component(job, evidence)
