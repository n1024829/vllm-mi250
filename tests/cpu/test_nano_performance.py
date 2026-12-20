"""Synthetic candidates and clocks only. No engine, network, Docker or checkpoint."""

import subprocess
import sys
from contextlib import nullcontext
from types import SimpleNamespace as NS
from zipfile import ZipFile

import pytest

from vllm_cdna2.io import digest, read
from vllm_cdna2.models.mistral5_nano import mini_4k, run_4k, session
from vllm_cdna2.models.mistral5_nano import performance as perf
from vllm_cdna2.models.mistral5_nano import qualification as q
from vllm_cdna2.models.mistral5_nano import qualification_worker as worker

REF = {n: dict(tokens=[100 + i] * 64, scores=[-1.0] * 64, finish="length") for i, n in enumerate(q.CASES)}
IDENTITY = dict(reference=perf.REFERENCE_SHA256)
BOUNDARY = [140] * 8


def mock_launch(name, limit, mode, level):
    assert limit > 0
    row = dict(
        stage="complete",
        manifest="kit",
        arm=name,
        flags=perf.flags(mode),
        identity=IDENTITY if name == "verify" else digest(IDENTITY),
    )
    if name == "verify":
        return row
    if name == "http":
        return dict(**row, boundary=BOUNDARY, over_limit="4097", seconds_4k=140)
    graph, prefill = perf.MODES[mode]
    trials = {}
    for case in perf.CASES:
        ref = REF[case.removeprefix("suffix-")]
        tokens = ref["tokens"][-8:] if case.startswith("suffix-") else ref["tokens"]
        trials[case] = [
            dict(
                digest=digest(tokens),
                finish="length",
                length=len(tokens),
                dispatch=[[0, 0], [graph * (len(tokens) - 1), prefill * 40 * case.startswith("suffix-")]],
                elapsed=t,
                ttft=1,
                decode_tps=10,
                prompt_tps=20,
            )
            for t in (7, 5, 6)
        ]
    full = level == "qualify"
    return dict(
        **row,
        mode=mode,
        full=full,
        trials=trials,
        peak_bytes=1024,
        stage_seconds={"load": 300},
        capture_seconds=[0.25] * graph,
        chat="same",
        boundary=digest(BOUNDARY),
        boundary_perf=dict(ttft=1, elapsed=2, decode_tps=8, prompt_tps=4088),
        isolation=dict(overlap=True, recovered=True),
        dispatch={phase: [[0, 0], [graph, prefill]] for phase in ("parity", "timing", "boundary")},
        passes=[dict(digest=mode, errors=dict.fromkeys(REF, 0.10))] * (1 + int(full)),
    )


def campaign(root, plan="qualify-combined", features=(True, True), launch=mock_launch, left=lambda: 6500):
    return perf.schedule(launch, root, left, plan, features, "kit", lambda: REF)


def test_both_orders_and_limits(tmp_path):
    result = campaign(tmp_path)
    assert (
        result["order"]
        == result["attempted_order"]
        == ["verify", "eager-1", "combined-1", "http", "combined-2", "eager-2"]
    )
    assert result["target_checks"] == result["http"] == "passed" and result["mtp"] == "deferred"
    assert not result["production_enabled"]
    assert result["reports"]["combined-2"]["cases"]["suffix-code"]["elapsed"] == dict(
        minimum=5, median=6, maximum=7
    )
    assert perf.flags("combined") == dict.fromkeys(perf.FLAGS, "1")
    assert perf.flags("eager") == dict.fromkeys(perf.FLAGS, "0")


@pytest.mark.parametrize(
    "features,modes",
    [
        ((True, True), list(perf.MODES)),
        ((True, False), ["eager", "graph"]),
        ((False, True), ["eager", "prefill"]),
        ((False, False), []),
    ],
)
def test_only_installed_paths(tmp_path, features, modes):
    path = tmp_path / "mock.whl"
    with ZipFile(path, "w") as z:
        z.writestr(session.PACKAGE + "performance.py", " ".join(perf.FLAGS))
        z.writestr(session.PACKAGE + "candidate.py", " ".join(f for f, on in zip(perf.FLAGS, features) if on))
    assert perf.available(path) == features
    result = campaign(tmp_path, "screen-all", features)
    assert result["target_checks"] != "passed" and result["http"] == "not planned"
    assert set(result["skipped"]) == set(perf.MODES) - set(modes) - {"eager"}
    if modes:
        assert result["status"] == "screened"
        assert result["orders"] == [[m + "-1" for m in modes], [m + "-2" for m in reversed(modes)]]
    else:
        assert result["status"] == "skipped" and not result["attempted_order"]


@pytest.mark.parametrize(
    "failure",
    [
        "rejected",
        "crash",
        "timeout",
        "missing",
        "parity",
        "dispatch",
        "partial-replay",
        "partial-prefill",
        "timing",
        "boundary",
        "manifest",
        "capture",
        "cancellation",
        "restart",
    ],
)
def test_fail_closed(tmp_path, failure):
    def launch(name, *args):
        row = mock_launch(name, *args)
        if name != ("combined-2" if failure == "restart" else "combined-1"):
            return row
        if failure == "rejected":
            row.update(stage="rejected", failure="mismatch")
        if failure == "crash":
            raise RuntimeError("lost worker")
        if failure == "timeout":
            raise subprocess.TimeoutExpired(name, 10)
        if failure == "missing":
            del row["peak_bytes"]
        if failure == "parity":
            row["passes"][0]["errors"]["english"] = 0.10001
        if failure == "dispatch":
            row["dispatch"]["timing"][1][0] = 0
        if failure == "partial-replay":
            row["trials"]["code"][1]["dispatch"][1][0] -= 1
        if failure == "partial-prefill":
            row["trials"]["suffix-code"][2]["dispatch"][1][1] -= 8
        if failure == "timing":
            row["trials"]["code"][1]["digest"] = "wrong"
        if failure == "boundary":
            row["boundary"] = "wrong"
        if failure == "manifest":
            row["manifest"] = "stale"
        if failure == "capture":
            row["capture_seconds"] = []
        if failure == "cancellation":
            row["isolation"]["recovered"] = False
        if failure == "restart":
            row["passes"][0]["digest"] = "changed"
        return row

    if failure == "rejected":
        assert campaign(tmp_path, launch=launch)["status"] == "rejected"
    else:
        with pytest.raises((RuntimeError, KeyError, ValueError, subprocess.TimeoutExpired)):
            campaign(tmp_path, launch=launch)
    state = read(tmp_path / "status.json")
    assert state["attempted_order"] == state["order"] + [state["stage"]]
    assert "orders" not in state and state["target_checks"] == "pending"


def test_exhaustion_before_launch(tmp_path):
    remaining = [900]

    def launch(*args):
        remaining[0] -= 180
        return mock_launch(*args)

    result = campaign(tmp_path, launch=launch, left=lambda: remaining[0])
    assert result["attempted_order"] == ["verify"] and result["status"] == "incomplete"


@pytest.mark.parametrize("failure", ["timeout", "rejection"])
def test_original_order_includes_failed_attempt(tmp_path, failure):
    def launch(name, limit):
        if name == "mtp-1":
            if failure == "timeout":
                raise subprocess.TimeoutExpired(name, limit)
            return dict(stage="rejected", failure="rollback")
        return dict(stage="complete", arm=name, boundary="same", passes=[dict(digest="same")] * 2)

    state = run_4k.schedule(launch, tmp_path, 5100, lambda: 0)
    assert state["attempted_order"] == ["verify", "target-1", "http", "mtp-1", "target-2"]
    assert state["order"] == ["verify", "target-1", "http", "target-2"]


@pytest.mark.parametrize(
    "available,minutes,last",
    [(True, 115, "retry"), (True, 90, "diagnostic"), (False, 115, "mini"), (True, 80, "diagnostic")],
)
def test_one_replacement_no_idle(tmp_path, available, minutes, last):
    calls = []
    left = [minutes * 60]

    def launch(name, budget, *, fixed, plan):
        calls.append(name)
        if name == "nano":
            left[0] -= 10 * 60
            return dict(status="rejected")
        if name == "mini":
            assert budget == 1200 and not fixed
            left[0] -= 1200
            return dict(status="complete")
        assert fixed == "new" and plan == ("screen-graph" if name == "diagnostic" else "qualify-graph")
        return dict(status="screened" if name == "diagnostic" else "complete")

    result = session.campaign_queue(
        tmp_path,
        launch,
        lambda: "new" if available and "mini" in calls else None,
        lambda: left[0],
        "qualify-graph",
        True,
    )
    assert calls == result["attempted_order"] and calls[-1] == last
    assert (result["status"] == "complete") == (last == "retry")
    assert left[0] == (minutes - 30) * 60


def test_no_fallback_on_crash(tmp_path):
    def crash(*args, **kwargs):
        raise RuntimeError("worker")

    with pytest.raises(RuntimeError):
        session.campaign_queue(tmp_path, crash, pytest.fail, lambda: 6600, "screen-all", True)
    assert read(tmp_path / "session.json")["attempted_order"] == ["nano"]


@pytest.mark.parametrize("arm", ["graph-1", "prefill-1", "combined-2", "eager-2"])
@pytest.mark.parametrize("remaining", [47, 48, 97, 98])
def test_screen_all_repair(tmp_path, arm, remaining):
    calls = []
    seconds = [110 * 60]

    def launch(name, budget, *, fixed, plan):
        calls.append((name, plan))
        if name == "nano":
            seconds[0] = remaining * 60
            return dict(status="rejected", stage=arm)
        assert fixed == "replacement" and budget <= seconds[0]
        return dict(status="screened")

    result = session.campaign_queue(
        tmp_path, launch, lambda: "replacement", lambda: seconds[0], "screen-all", True
    )
    if remaining < 48:
        assert calls == [("nano", "screen-all")]
    elif remaining < 98:
        mode = arm.split("-")[0].replace("eager", "graph")
        assert calls[-1] == ("diagnostic", "screen-" + mode)
        assert result["diagnostic"]["status"] == "screened"
    else:
        assert calls[-1] == ("retry", "screen-all")
    assert result["status"] == ("screened" if remaining >= 98 else "rejected")


def test_repairs_include_kernels_but_exclude_controller_and_oracles():
    for name in ("decode_graph", "prefill", "prefill_attention"):
        assert session.PACKAGE + name + ".py" in session.PATCHABLE
    for name in ("session", "run_4k", "qualification_worker", "performance", "reference_4k", "mini_4k"):
        assert session.PACKAGE + name + ".py" not in session.PATCHABLE


def test_counter_contract_and_capture_isolation():
    target = NS(decode_graph=NS(replay_count=1), model=NS(ordered=NS(prefill_count=2)))
    before = perf.counters(target)
    for mode, after in zip(perf.MODES, ([1, 2], [2, 2], [1, 3], [2, 3]), strict=True):
        assert tuple(perf.dispatch(mode, before, after)) == perf.MODES[mode]
    for after in ([0, 2], [True, 2], [3, 2]):
        with pytest.raises(ValueError):
            perf.dispatch("eager", before, after)
    fake = NS(cuda=NS(graph=nullcontext))
    samples = []
    with perf.capture_times(fake, samples), fake.cuda.graph():
        pass
    assert fake.cuda.graph is nullcontext and len(samples) == 1


def test_mini_individual_metric_deltas(monkeypatch, tmp_path):
    assert mini_4k.draft_status(tmp_path) == "absent"
    (tmp_path / "mtp.safetensors").touch()
    assert mini_4k.draft_status(tmp_path) == "invalid"
    monkeypatch.setattr(
        mini_4k.serve,
        "stream_request",
        lambda *a: dict(output_token_ids=[1] * 8, status="pass", start=1, end=4, ttft_s=0.5, tpot_s=0.3),
    )
    for count in (1, 2):
        rows = iter([dict(queue=(0, 0), prefill=(0, 0)), dict(queue=(count, 0.1), prefill=(1, 0.4))])
        monkeypatch.setattr(mini_4k, "metrics", lambda: next(rows))
        if count == 1:
            row = mini_4k.stream([1] * 511, dict(token_ids=[1] * 8), "a")
            assert (row["queue_s"], row["prefill_s"], row["elapsed_s"]) == (0.1, 0.4, 3)
        else:
            with pytest.raises(ValueError, match="Ambiguous"):
                mini_4k.stream([1] * 511, dict(token_ids=[1] * 8), "a")


def test_mini_grid(monkeypatch, tmp_path):
    budgets = []

    def serving(trial, *args):
        budgets.append(trial["chunk_budget"])
        return nullcontext(dict(workers=[dict(rank=0)]))

    monkeypatch.setattr(mini_4k.serve, "serving", serving)
    monkeypatch.setattr(
        mini_4k.serve,
        "greedy_batch",
        lambda prompts, max_tokens: [
            dict(prompt_token_ids=p, token_ids=p[:8], logprobs=[-1] * 8) for p in prompts
        ],
    )
    monkeypatch.setattr(mini_4k, "stream", lambda p, *args: dict(size=len(p)))
    monkeypatch.setattr(mini_4k.catalog, "checkpoint_identity", lambda _: 1)
    mini_4k.boundary_probe(None, tmp_path, 1)
    assert budgets == [512, 1024]
    rows = read(tmp_path / "streams.json")
    assert len(rows) == 72 and [r["size"] for r in rows[:36:3]] == [
        511,
        512,
        513,
        767,
        768,
        769,
        769,
        768,
        767,
        513,
        512,
        511,
    ]


@pytest.mark.parametrize("broken,full", [(False, False), (True, False), (False, True)])
def test_synthetic_combined_worker_checks_dispatch_before_timing(tmp_path, monkeypatch, broken, full):
    arm = "combined-1"
    (tmp_path / arm).mkdir()
    target = NS(
        decode_graph=NS(replay_count=0), model=NS(ordered=NS(prefill_count=0), serial_projections=True), tp=1
    )
    engine = NS(vllm_config=NS(compilation_config=NS(static_forward_context={})))
    cuda = NS(
        graph=nullcontext,
        get_device_name=lambda i: "mock",
        max_memory_allocated=lambda: 1024,
        mem_get_info=lambda: (100, 1100),
    )

    def llm(**settings):
        assert settings["enforce_eager"] and "speculative_config" not in settings
        with cuda.graph():
            pass
        return NS(llm_engine=engine, apply_model=lambda fn: [fn(target)])

    monkeypatch.setitem(sys.modules, "torch", NS(cuda=cuda))
    monkeypatch.setitem(sys.modules, "vllm", NS(LLM=llm))
    monkeypatch.setitem(sys.modules, "vllm.plugins", NS(load_general_plugins=lambda: None))
    monkeypatch.setitem(sys.modules, worker.__package__ + ".integration", NS(CDNA2NanoForCausalLM=NS))
    monkeypatch.setattr(worker, "check_environment", lambda _: {})
    monkeypatch.setattr(worker, "sampling", lambda n: n)
    monkeypatch.setattr(worker.nf, "clear_state", lambda *a, **kw: 72)
    monkeypatch.setattr(q, "worker_inputs", lambda *a: ({n: worker.prefix(r) for n, r in REF.items()}, REF))
    seen = []

    def advance():
        target.decode_graph.replay_count += int(not broken)
        target.model.ordered.prefill_count += 1

    def generate(engine, prompt, tag, params, *, cap=8):
        assert params == cap
        advance()
        if tag.endswith("-rewarm"):
            assert seen[-1] == "boundary"
            seen.append("rewarm")
            with cuda.graph():
                return worker.prefix(REF["english"])
        name = tag.split("-")[-1]
        seen.append(name)
        return REF[name] if cap == 64 else worker.prefix(REF[name])

    def trial(engine, name, tag, ref, *, suffix):
        if full:
            assert seen[-2:] == ["boundary", "rewarm"]
        else:
            assert len(seen) == 12
        target.decode_graph.replay_count += 7 if suffix else 63
        target.model.ordered.prefill_count += 40 if suffix else 0
        case = ("suffix-" if suffix else "") + name
        return mock_launch(arm, 1, "combined", "screen")["trials"][case][0]

    monkeypatch.setattr(worker.nf, "generate", generate)
    monkeypatch.setattr(worker, "trial", trial)
    if full:
        boundary = dict(worker.prefix(REF["english"]), ttft=1, elapsed=2, decode_tps=7)
        (tmp_path / "eager-1").mkdir()
        session.save(tmp_path / "eager-1" / "boundary.json", boundary)

        def long_request(*args):
            advance()
            seen.append("boundary")
            with cuda.graph():
                return boundary

        monkeypatch.setattr(worker, "nf_generate_boundary", long_request)
        monkeypatch.setattr(worker, "concurrent", lambda *a: dict(overlap=True, recovered=True))
        monkeypatch.setattr(worker, "text_check", lambda *a: "same")

    def run():
        level = "qualify" if full else "screen"
        worker.run("mock", None, tmp_path, arm, {}, mode="combined", level=level, manifest="kit")

    if broken:
        with pytest.raises(ValueError, match="dispatch"):
            run()
        assert not (tmp_path / arm / "trials.json").exists()
    else:
        run()
        result = read(tmp_path / arm / "result.json")
        summary = perf.summary(result, "combined", full, REF, result)
        assert len(summary["capture_seconds"]) == (3 if full else 1)
        assert len(result["passes"]) == (2 if full else 1)


@pytest.mark.parametrize("failure", [None, "changed", "timeout", "missing"])
def test_supervisor_plumbing_and_cleanup(monkeypatch, tmp_path, failure):
    args = NS(
        kit=tmp_path,
        model=tmp_path,
        sha256="kit",
        out=tmp_path / "new",
        approved_run="new",
        campaign="screen-graph",
        stop_epoch=run_4k.time.time() + 3600,
    )
    session.save(tmp_path / "manifest.json", dict(wheel="test.whl"))
    monkeypatch.setattr(run_4k, "sys", NS(platform="linux", executable="test"))
    monkeypatch.setattr(run_4k, "verify", lambda *args: None)
    monkeypatch.setattr(run_4k, "sha", lambda _: "wrong" if failure == "changed" else perf.REFERENCE_SHA256)
    monkeypatch.setattr(perf, "available", lambda _: (True, False))
    monkeypatch.setattr(q, "worker_inputs", lambda *args: (None, REF))
    launched = []
    killed = []
    monkeypatch.setattr(run_4k, "signal", NS(SIGTERM=15, SIGKILL=9, signal=lambda *a: None))
    monkeypatch.setattr(
        run_4k, "os", NS(environ=dict.fromkeys(perf.FLAGS, "1"), killpg=lambda pid, sig: killed.append(sig))
    )

    class Process:
        pid = 42

        def __init__(self, cmd, *, env, start_new_session, **kwargs):
            name, _, level, _, mode = cmd[-5:]
            assert start_new_session and env["NANO_RUN_ID"] == "new"
            assert level == "screen" and env["VLLM_CDNA2_NANO_4K"] == "1"
            assert all(env[k] == v for k, v in perf.flags(mode).items())
            launched.append(name)
            self.hung = failure == "timeout" and name == "graph-1"
            if failure != "missing":
                session.save(args.out / name / "result.json", mock_launch(name, 1, mode, level))

        def wait(self, timeout):
            if self.hung and 9 not in killed:
                raise subprocess.TimeoutExpired("fake", timeout)
            return 0

        def poll(self):
            return None if self.hung else 0

    monkeypatch.setattr(
        run_4k, "subprocess", NS(Popen=Process, STDOUT=None, TimeoutExpired=subprocess.TimeoutExpired)
    )
    if failure:
        with pytest.raises(
            {"changed": ValueError, "timeout": subprocess.TimeoutExpired, "missing": FileNotFoundError}[
                failure
            ]
        ):
            run_4k.supervise(args)
        if failure == "changed":
            assert not launched
        else:
            assert read(args.out / "status.json")["status"] == "stopped"
            assert killed == ([15, 9] if failure == "timeout" else [])
    else:
        run_4k.supervise(args)
        assert launched == ["verify", "eager-1", "graph-1", "graph-2", "eager-2"]
