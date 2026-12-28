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


@pytest.fixture(autouse=True)
def synthetic_4k(monkeypatch):
    monkeypatch.setattr(perf, "BOUNDARY_OUTPUT", digest(BOUNDARY))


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

        def batch():
            return [
                dict(
                    index=i,
                    prompt_token_ids=q.CASES[case][1],
                    token_ids=REF[case]["tokens"][:8],
                    finish_reason="length",
                    text="answer",
                )
                for i, case in enumerate(("english", "code"))
            ]

        return dict(
            completions=batch(),
            replay=batch(),
            chat=dict(token_ids=[4], finish_reason="stop", message=dict(content="4")),
            **row,
            boundary=BOUNDARY,
            over_limit="Maximum context length is 4096 tokens",
            recovered=True,
            seconds_4k=140,
        )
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
                last_token_seconds=t - 0.25,
                decode_tps=(len(tokens) - 1) / (t - 1.25),
                prompt_tps=len(q.CASES[case.removeprefix("suffix-")][1]) + len(ref["tokens"]) - len(tokens),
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
        chat=dict(tokens=[4], finish="stop", text="4"),
        boundary=digest(BOUNDARY),
        mixed=digest(BOUNDARY),
        boundary_perf={
            phase: dict(
                ttft=1,
                elapsed=2,
                decode_tps=7,
                prompt_tps=4088,
                digest=digest(BOUNDARY),
                max_error=0.1,
                dispatch=[[0, 0], [graph * (7 - cold), prefill * 320]],
                captures=[0.1] * (graph * cold),
            )
            for phase, cold in (("first", 1), ("warm", 0))
        },
        isolation=dict(overlap=True, recovered=True),
        dispatch={phase: [[0, 0], [graph, prefill]] for phase in ("parity", "timing", "mixed")},
        passes=[dict(digest=digest(mode), errors=dict.fromkeys(REF, 0.10))] * (1 + int(full)),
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


def test_independent_4k_orders_and_phases(tmp_path):
    def launch(name, *args):
        row = mock_launch(name, *args)
        if name == "combined-2":
            row["boundary_perf"]["warm"].update(ttft=3, elapsed=4, prompt_tps=4088 / 3)
        return row

    stats = campaign(tmp_path, launch=launch)["boundary_stats"]
    assert stats["combined"]["warm"]["ttft"] == dict(minimum=1, median=2, maximum=3)
    assert stats["combined"]["first"]["ttft"]["median"] == stats["eager"]["warm"]["ttft"]["median"] == 1


@pytest.mark.parametrize(
    "stage,mutate",
    [
        ("eager-1", lambda r: r["boundary_perf"]["first"].update(digest="other")),
        ("combined-1", lambda r: r["boundary_perf"]["first"].update(dispatch=[[0, 0], [5, 320]])),
        ("combined-1", lambda r: r["boundary_perf"]["warm"].update(dispatch=[[0, 0], [6, 320]])),
        ("combined-2", lambda r: r["boundary_perf"]["warm"].update(dispatch=[[0, 0], [7, 319]])),
        ("combined-2", lambda r: r["boundary_perf"]["first"].update(max_error=0.1001)),
        ("combined-2", lambda r: r["boundary_perf"]["warm"].update(captures=[0.12])),
        ("combined-2", lambda r: r["boundary_perf"]["warm"].update(elapsed=float("inf"))),
        ("combined-2", lambda r: r["boundary_perf"]["warm"].update(prompt_tps=16)),
        ("combined-2", lambda r: r["dispatch"].update(mixed=[[0, 0], [0, 320]])),
        ("eager-2", lambda r: r.update(mixed="other")),
        ("eager-2", lambda r: r["boundary_perf"].pop("first")),
        ("http", lambda r: r.update(over_limit="unrelated error")),
        ("http", lambda r: r.update(seconds_4k=float("inf"))),
    ],
)
def test_reject_invalid_4k_evidence(tmp_path, stage, mutate):
    def launch(name, *args):
        row = mock_launch(name, *args)
        if name == stage:
            mutate(row)
        return row

    with pytest.raises((KeyError, ValueError)):
        campaign(tmp_path, launch=launch)
    state = read(tmp_path / "status.json")
    assert state["stage"] == stage and state["status"] == "stopped"
    assert "boundary_stats" not in state


def test_changed_4k_prompt_rejected_before_launch(tmp_path, monkeypatch):
    monkeypatch.setattr(q, "boundaries", lambda: [1] * 4088)
    with pytest.raises(ValueError, match="fixture"):
        campaign(tmp_path, launch=pytest.fail)


def test_qualification_work_floor(tmp_path):
    with pytest.raises(ValueError, match="Insufficient campaign time"):
        session.campaign_queue(tmp_path, pytest.fail, pytest.fail, lambda: 5399, "qualify-combined", False)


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
            row["passes"][0]["digest"] = digest("changed")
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


@pytest.mark.parametrize(
    "stage,mutate",
    [
        ("http", lambda r: r.update(over_limit="storage failure 140960 bytes")),
        ("http", lambda r: r.update(over_limit="internal error 4097")),
        ("http", lambda r: r.update(over_limit="maximum context length is 8192, received 4096")),
        ("eager-1", lambda r: r["passes"][0].update(digest="")),
        ("eager-1", lambda r: r["trials"]["suffix-code"][0].update(prompt_tps=7)),
        ("combined-2", lambda r: r["trials"]["code"][0].update(decode_tps=1000000)),
        ("eager-2", lambda r: r["trials"]["english"][0].update(last_token_seconds=8)),
        ("http", lambda r: r.update(recovered=False)),
        ("http", lambda r: r["replay"].pop()),
        ("http", lambda r: r["completions"][1].update(index=True)),
        ("http", lambda r: r["replay"][1].update(token_ids=[0] * 8)),
        ("http", lambda r: r["chat"].update(token_ids=[5])),
        ("combined-1", lambda r: r["isolation"].update(recovered="false")),
        ("eager-1", lambda r: r["isolation"].update(overlap=1)),
        ("eager-1", lambda r: r["passes"][0]["errors"].update(code=False)),
        ("combined-1", lambda r: r["boundary_perf"]["first"].update(max_error=False)),
        ("combined-2", lambda r: r["trials"]["code"][0].update(ttft=True)),
        ("eager-2", lambda r: r["trials"]["code"][0].update(elapsed=0.5)),
    ],
)
def test_malformed_success_cannot_qualify(tmp_path, stage, mutate):
    def launch(name, *args):
        row = mock_launch(name, *args)
        if name == stage:
            mutate(row)
        return row

    with pytest.raises(ValueError):
        campaign(tmp_path, launch=launch)
    state = read(tmp_path / "status.json")
    assert state["stage"] == stage and state["status"] == "stopped"
    assert state["target_checks"] == "pending" and "boundary_stats" not in state


def test_last_control_requires_twenty_minutes(tmp_path):
    remaining = [5400]

    def launch(name, limit, *args):
        charge = {"verify": 300, "eager-1": 1300, "combined-1": 900, "http": 600, "combined-2": 1101}
        assert charge[name] <= limit
        remaining[0] -= charge[name]
        return mock_launch(name, limit, *args)

    result = campaign(tmp_path, launch=launch, left=lambda: remaining[0])
    assert result["stage"] == "eager-2" and result["status"] == "incomplete"
    assert "eager-2" not in result["attempted_order"] and "boundary_stats" not in result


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
    [(True, 110, "retry"), (True, 109, "diagnostic"), (False, 105, "mini"), (True, 90, "diagnostic")],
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
            left[0] -= 600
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
    assert left[0] == (minutes - 20) * 60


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


@pytest.mark.parametrize(
    "broken,full,launch", [(False, False, 1), (True, False, 1), (False, True, 1), (False, True, 2)]
)
def test_synthetic_combined_worker_checks_dispatch_before_timing(tmp_path, monkeypatch, broken, full, launch):
    # Synthetic loads can complete inside one Windows monotonic clock tick.
    monkeypatch.setattr(worker, "time", NS(monotonic=iter(range(100)).__next__))
    arm = f"combined-{launch}"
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
        boundary = dict(worker.prefix(REF["english"]), tokens=BOUNDARY, ttft=1, elapsed=2, decode_tps=7)
        (tmp_path / "eager-1").mkdir()
        session.save(tmp_path / "eager-1" / "boundary.json", boundary)
        if launch == 2:
            (tmp_path / "combined-1").mkdir()
            session.save(tmp_path / "combined-1" / "boundary.json", boundary)
            session.save(tmp_path / "combined-1" / "result.json", dict(chat="same"))

            def mixed(engine, prompts, expected, tag, *, limit_case):
                assert len(prompts["boundary"]) == 4088 and limit_case == "boundary"
                assert seen[-2:] == ["boundary", "boundary"]
                advance()
                return expected

            monkeypatch.setattr(worker, "simultaneous", mixed)

        def long_request(engine, tag):
            cold = tag.endswith("-first")
            target.decode_graph.replay_count += 7 - cold
            target.model.ordered.prefill_count += 320
            seen.append("boundary")
            with cuda.graph() if cold else nullcontext():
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
        assert result["run_id"] == tmp_path.name
        summary = perf.summary(result, "combined", full, REF, result)
        assert len(summary["capture_seconds"]) == (3 if full else 1)
        assert len(result["passes"]) == (2 if full else 1)
        assert (tmp_path / arm / "mixed.json").exists() == (launch == 2)


@pytest.mark.parametrize(
    "failure", [None, "changed", "timeout", "missing", "stale", "partial", "crash", "interrupt"]
)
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

    def killpg(pid, sig):
        assert pid == 42
        if launched[-1] != "graph-1" or failure not in ("timeout", "interrupt", "crash"):
            raise ProcessLookupError
        killed.append(sig)

    monkeypatch.setattr(run_4k, "os", NS(environ=dict.fromkeys(perf.FLAGS, "1"), killpg=killpg))

    class Process:
        pid = 42

        def __init__(self, cmd, *, env, start_new_session, **kwargs):
            name, _, level, _, mode = cmd[-5:]
            assert start_new_session and env["NANO_RUN_ID"] == args.out.name
            assert level == "screen" and env["VLLM_CDNA2_NANO_4K"] == "1"
            assert all(env[k] == v for k, v in perf.flags(mode).items())
            launched.append(name)
            self.fault = failure if name == "graph-1" else None
            self.running = self.fault in ("timeout", "interrupt")
            receipt = args.out / name / "result.json"
            if self.fault == "partial":
                receipt.write_text('{"stage":"complete",')
            elif self.fault != "missing":
                run_id = "previous" if self.fault == "stale" else args.out.name
                session.save(receipt, dict(mock_launch(name, 1, mode, level), run_id=run_id))

        def wait(self, timeout):
            if self.fault == "interrupt" and not killed:
                raise InterruptedError
            if self.fault == "timeout" and 9 not in killed:
                raise subprocess.TimeoutExpired("fake", timeout)
            self.running = False
            return 1 if self.fault == "crash" else 0

        def poll(self):
            return None if self.running else 0

    monkeypatch.setattr(
        run_4k, "subprocess", NS(Popen=Process, STDOUT=None, TimeoutExpired=subprocess.TimeoutExpired)
    )
    if failure:
        error = dict(
            changed=ValueError,
            timeout=subprocess.TimeoutExpired,
            missing=FileNotFoundError,
            stale=ValueError,
            partial=ValueError,
            interrupt=InterruptedError,
            crash=ValueError,
        )
        with pytest.raises(error[failure]):
            run_4k.supervise(args)
        if failure == "changed":
            assert not launched
            return
        stopped = read(args.out / "status.json")
        assert stopped["status"] == "stopped" and stopped["order"] == ["verify", "eager-1"]
        assert stopped["attempted_order"] == launched == ["verify", "eager-1", "graph-1"]
        assert killed == {"timeout": [15, 9], "interrupt": [15, 9], "crash": [9]}.get(failure, [])
        with pytest.raises(FileExistsError):
            run_4k.supervise(args)
        # Keep the failed receipt and retry from verify with fresh control data.
        failure = None
        launched.clear()
        args.approved_run = "retry"
        args.out = tmp_path / "retry"
    run_4k.supervise(args)
    assert launched == ["verify", "eager-1", "graph-1", "graph-2", "eager-2"]
    final = read(args.out / "status.json")
    assert final["status"] == "screened"
    if args.approved_run == "retry":
        assert read(tmp_path / "new" / "status.json") == stopped
        assert final["reports"]["eager-2"] == final["reports"]["eager-1"] == stopped["reports"]["eager-1"]


@pytest.mark.parametrize("mode", ["graph", "prefill"])
@pytest.mark.parametrize("phase", ["first", "warm"])
@pytest.mark.parametrize("corrupt", [None, 0, 1])
def test_isolated_4k_dispatch(tmp_path, mode, phase, corrupt):
    def launch(name, *args):
        row = mock_launch(name, *args)
        if name == mode + "-2" and corrupt is not None:
            # Reject a missing call or any dispatch through a disabled path.
            counters = row["boundary_perf"][phase]["dispatch"][1]
            counters[corrupt] = counters[corrupt] - 1 if counters[corrupt] else 1
        return row

    plan = "qualify-" + mode
    if corrupt is None:
        result = campaign(tmp_path, plan, launch=launch)
        assert result["status"] == "complete"
        assert result["orders"] == [["eager-1", mode + "-1"], [mode + "-2", "eager-2"]]
        assert set(result["boundary_stats"]) == {"eager", mode}
    else:
        with pytest.raises(ValueError, match="dispatch"):
            campaign(tmp_path, plan, launch=launch)
        state = read(tmp_path / "status.json")
        assert state["stage"] == mode + "-2" and state["status"] == "stopped"
        assert "boundary_stats" not in state


def test_worker_entry_point_stamps_verified_http_and_rejected_receipts(monkeypatch, tmp_path):
    from vllm_cdna2.models.mistral5_nano import http_4k

    def invoke(arm):
        (tmp_path / arm).mkdir()
        argv = ["test", "worker", "model", "kit", "manifest", str(tmp_path), arm, "--variant", "graph"]
        monkeypatch.setattr(sys, "argv", [*argv, "--level", "screen"])
        run_4k.main()
        row = read(tmp_path / arm / "result.json")
        assert (row["arm"], row["run_id"], row["manifest"]) == (arm, tmp_path.name, "manifest")
        return row

    for k, v in {**run_4k.ENV, **perf.flags("graph"), "NANO_RUN_ID": tmp_path.name}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(run_4k, "verify", lambda *a: None)
    monkeypatch.setattr(q, "inputs", lambda *a, **kw: (None, None, IDENTITY))
    monkeypatch.setattr(q, "check_mount", lambda *a: None)
    monkeypatch.setattr(q, "check_tokenizer", lambda *a: None)
    monkeypatch.setitem(sys.modules, "vllm.tokenizers.registry", NS(get_tokenizer=lambda *a, **kw: None))
    assert invoke("verify")["stage"] == "complete"

    def reject(*args, **kwargs):
        raise ValueError("synthetic rejection")

    monkeypatch.setattr(worker, "run", reject)
    assert invoke("graph-2")["stage"] == "rejected"

    server = NS(poll=lambda: None, terminate=lambda: None, wait=lambda **kw: 0)
    client = NS(request=lambda *a: None, getresponse=lambda: NS(status=200), close=lambda: None)
    monkeypatch.setattr(http_4k, "subprocess", NS(Popen=lambda *a, **kw: server))
    monkeypatch.setattr(http_4k, "HTTPConnection", lambda *a, **kw: client)
    monkeypatch.setattr(http_4k, "worker_inputs", lambda *a: (REF, {}))
    monkeypatch.setattr(http_4k, "exercise", lambda *a: {})
    (tmp_path / "graph-1").mkdir()
    session.save(tmp_path / "graph-1" / "result.json", dict(chat={}))
    session.save(tmp_path / "graph-1" / "boundary.json", {})
    assert invoke("http")["stage"] == "complete"


@pytest.mark.skipif(sys.platform != "linux", reason="Linux campaign supervisor")
def test_repeated_termination_resumes_only_after_cleanup(monkeypatch, tmp_path):
    import signal

    previous = signal.getsignal(signal.SIGTERM)
    sent = []
    process = NS(pid=42, returncode=None)
    process.poll = lambda: process.returncode

    def wait(timeout):
        if len(sent) == 1:
            signal.raise_signal(signal.SIGTERM)
            signal.raise_signal(signal.SIGTERM)
            raise subprocess.TimeoutExpired("synthetic", timeout)
        process.returncode = -signal.SIGKILL

    def interrupted(*args):
        handler = signal.getsignal(signal.SIGTERM)
        try:
            signal.raise_signal(signal.SIGTERM)
        finally:
            try:
                run_4k.reap_worker(process)
            finally:
                assert signal.getsignal(signal.SIGTERM) is handler

    process.wait = wait
    monkeypatch.setattr(run_4k, "os", NS(killpg=lambda pid, sig: sent.append(sig)))
    monkeypatch.setattr(run_4k, "run_stages", interrupted)
    args = NS(out=tmp_path / "test", approved_run="test", stop_epoch=run_4k.time.time() + 3600)
    with pytest.raises(InterruptedError, match="during worker cleanup"):
        run_4k.supervise(args)
    assert signal.getsignal(signal.SIGTERM) is previous
    assert sent == [signal.SIGTERM, signal.SIGKILL]
    assert process.returncode == -signal.SIGKILL


@pytest.mark.skipif(sys.platform != "linux", reason="Linux campaign supervisor")
@pytest.mark.parametrize("early", [False, True])
def test_real_worker_group_cleanup(early):
    import os
    import select
    import signal
    from contextlib import ExitStack

    # Start both members as children of the test so it can reap both.
    with ExitStack() as stack:

        def spawn(group, handler):
            program = (
                f"import os, signal; os.setpgid(0, {group}); "
                f"signal.signal(signal.SIGTERM, signal.{handler}); "
                "print('ready', flush=True); signal.pause()"
            )
            p = stack.enter_context(subprocess.Popen([sys.executable, "-c", program], stdout=subprocess.PIPE))
            stack.callback(p.kill)
            assert select.select([p.stdout], [], [], 5)[0] and p.stdout.readline() == b"ready\n"
            assert os.getpgid(p.pid) == (group or p.pid)
            return p

        leader = spawn(0, "SIG_DFL")
        member = spawn(leader.pid, "SIG_IGN")
        if early:
            leader.terminate()
            assert leader.wait(timeout=5) == -signal.SIGTERM
        run_4k.reap_worker(leader)
        assert leader.returncode == -signal.SIGTERM
        assert member.wait(timeout=5) == -signal.SIGKILL
