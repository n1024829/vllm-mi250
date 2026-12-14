"""No server, GPU, network or model files. Exercise real proposal receipts."""

from pathlib import Path
import runpy

import pytest

from cdna2 import draft_evidence, parity_check, plan, profile, spec_bench, stage
from cdna2.io import read, rows, save, save_rows

fake = runpy.run_path(str(Path(__file__).parents[3] / "scripts/dspark-rehearse.py"))["fake"]


def test_handoff_selects_only_mini_and_dspark(tmp_path):
    root = Path(__file__).parents[3]
    handoff = runpy.run_path(str(root / "scripts/parity-handoff.py"))
    jobs = handoff["plan"](root)
    selected = {job["name"]: job for job in jobs}
    assert len(selected) == len(jobs) == 17
    assert selected["architecture"]["needs"] == ["witness"]
    assert "tests/tiers/architecture/test_attention.py" in selected["architecture"]["argv"]
    assert set(selected["smoke"]["needs"]) == {
        "chunked", "trace-eager-check", "trace-graph-check", "trace-unsplit-check",
        "model-eager", "model-decode-graph",
    }
    assert selected["eager"]["needs"] == ["smoke"]
    assert selected["graph"]["needs"] == ["eager"]
    for name in ("smoke", "eager", "graph"):
        args = selected[name]["argv"]
        assert args[args.index("--method") + 1] == "dspark"
    assert "--eager-results" in selected["graph"]["argv"]
    payload = {p.relative_to(root).as_posix() for p in handoff["inventory"](root)}
    assert {
        "scripts/mi210/reasoning.py", "tests/inkling_helpers/mini_probe.py",
        "scripts/mi210/native.py", "scripts/mi210/rehearse_native.py",
        "scripts/mi210/decode_profile.py", "scripts/mi210/decode_trace.py", "scripts/mi210/fake_decode.py",
        "cdna2/backend.py", "cdna2/data/upstream.lock.json", "licenses/NOTICE.txt", "licenses/LICENSE-2.0.txt",
        "plugin/cdna2_inkling/ops/attention.py", "plugin/profiles/mini_parity/ops/attention.py",
        "tests/inkling_helpers/mini_cases.py", "tests/inkling_helpers/mini_locks.json",
        "scripts/dspark_skip.py",
        "scripts/fusion_dry.py", "scripts/fusion_bench.py", "scripts/fusion-hardware.sh",
        "scripts/dspark_cost.py", "scripts/dspark_device.py", "scripts/dspark_fake.py",
        "scripts/dspark_native_proof.py", "scripts/dspark_simulation.py",
        "scripts/dspark_pair.py", "scripts/dspark_summary.py", "scripts/dspark_workloads.py",
        "configs/dspark-hypothetical.json", "configs/dspark-workloads.json",
        "scripts/prefill_bench.py", "scripts/prefill_stage.py", "scripts/prefill-hardware.sh",
        "tests/inkling_helpers/prefill_device.py",
    } <= payload
    for module in ("cpu_responses", "cpu_response_quality", "cpu_reference", "cpu_dspark", "cpu_scheduler",
                   "cpu_prefill", "cpu_fusion", "cpu_context", "paired_report"):
        assert {f"scripts/{module}.py", f"tests/tiers/cpu/test_{module}.py"} <= payload
    assert all((root / name).is_file() for name in payload)
    tests = {name for name in payload if name.startswith("tests/")}
    for job in jobs:
        for arg in job["argv"]:
            if arg.startswith("tests/"):
                assert arg.split("::")[0] in tests
    assert not any(s in file for file in tests
                   for s in ("test_expert_paths", "test_tiny_ergo", "small_model/", "test_dflash"))
    with pytest.raises(ValueError, match="Missing runtime_cpu"):
        handoff["plan"](tmp_path)


def simulate(directory, mode="eager", **kw):
    return fake(directory, mode, method="dspark", blocks=2, **kw)


def test_startup_is_not_decode_or_permission_to_fall_back(tmp_path):
    simulate(tmp_path / "smoke", smoke=True)
    assert read(tmp_path / "smoke/result.json")["paired_decode_speedup"] is None
    order = simulate(tmp_path / "eager")
    assert order == simulate(tmp_path / "graph", "decode-graph")
    assert order == [("none", 0), ("dspark", 0), ("dspark", 1), ("none", 1)]
    for index in range(2):
        path = tmp_path / f"graph/dspark-{index}"
        assert read(path / "draft-execution.json")["modes"] == ["decode-graph", "eager"]
        verified = read(path / "draft-verification.json")
        assert verified["by_phase"]["startup"] == {"startup/eager": 2}
        assert verified["by_phase"]["recovery"]["batched/decode-graph"] == 2
        assert verified["measured_serial"] == 66 and verified["steps"] == 64
        assert read(path / "graphs.json")["minimum"] == 64
    assert read(tmp_path / "graph/result.json")["gates_passed"]


def test_prefill_and_mixed_calls():
    row = dict(
        phase="recovery",
        seq=9,
        execution="eager",
        num_reqs=1,
        width=8,
        padded=8,
        draft_tokens=0,
        has_prefill=True,
        scheduled=[8],
        is_prefilling=[True],
        decode_graph_eligible=False,
    )
    assert draft_evidence.classify(row, "decode-graph", 8) == "prefill"
    with pytest.raises(ValueError, match="execution"):
        draft_evidence.classify(dict(row, decode_graph_eligible=True), "decode-graph", 8)
    row.update(
        num_reqs=2, width=512, padded=512, draft_tokens=7, scheduled=[8, 504], is_prefilling=[False, True]
    )
    with pytest.raises(ValueError, match="execution"):
        draft_evidence.classify(row, "decode-graph", 8)
    row["execution"] = "decode-graph"
    assert draft_evidence.classify(row, "decode-graph", 8) == "mixed"


@pytest.mark.parametrize(
    "fault",
    [
        "recovery-fallback",
        "batched-fallback",
        "warmup-fallback",
        "measured-fallback",
        "execution",
        "short-draft",
        "short-target",
        "zero",
        "position",
        "same-prompt",
        "dispatch",
        "graph",
        "mismatch",
        "warmup",
        "cache",
        "both-drift",
    ],
)
def test_missing_or_inconsistent_live_evidence(tmp_path, fault):
    simulate(tmp_path / "eager")
    with pytest.raises(ValueError):
        simulate(tmp_path / "graph", "decode-graph", fault=fault)
    result = read(tmp_path / "graph/result.json")
    assert not result["gates_passed"] and result["paired_decode_speedup"] is None


@pytest.mark.parametrize(
    "fault",
    [
        "start",
        "missing",
        "sequence",
        "order",
        "recovery",
        "prompt",
        "block",
        "command",
        "width",
        "lifetime",
        "rollup",
        "worker",
    ],
)
def test_rederive_eager_even_after_manifest_rewritten(tmp_path, fault):
    directory = tmp_path / "eager"
    simulate(directory)
    path = directory / "dspark-1"
    calls = rows(path / "draft-calls.jsonl")
    if fault == "start":
        calls[-1]["start_id"] = "stale"
    elif fault == "missing":
        calls = calls[:2]
    elif fault == "sequence":
        calls[4]["seq"] += 1
    elif fault == "order":
        calls[-1]["phase"] = "recovery"
    elif fault == "width":
        calls[-1]["draft_tokens"] = 0
    elif fault == "recovery":
        record = read(path / "isolation.json")
        record["checks"][1]["observed"]["token_ids"][0] += 1
        save(path / "isolation.json", record)
    elif fault == "command":
        save(path / "server-command.json", ["unrelated"])
    elif fault == "lifetime":
        save(path / "draft-execution.json", {"modes": ["eager"]})
    elif fault == "rollup":
        save(path / "draft-verification.json", {})
    elif fault == "worker":
        save(path / "worker-0.json", {"method": "dspark", "rank": 1})
    else:
        data = rows(path / "requests.jsonl")
        if fault == "block":
            data[-1]["block"] += 1
        else:
            data[-1]["prompt_token_ids"][0] += 1
        save_rows(path / "requests.jsonl", data)
    save_rows(path / "draft-calls.jsonl", calls)
    report = read(directory / "result.json")
    report["evidence"] = spec_bench.evidence(directory)
    save(directory / "result.json", report)
    with pytest.raises(ValueError):
        spec_bench.require_eager(directory, report["plan"])


@pytest.mark.parametrize("package", ["cdna2_inkling", "profiles/mini_parity"])
def test_plugin_source_is_part_of_campaign_identity(tmp_path, package):
    source = tmp_path / "plugin" / package / "ops/attention.py"
    source.parent.mkdir(parents=True)
    source.write_text("first")
    original = plan.code_hash(tmp_path)
    source.write_text("changed")
    assert plan.code_hash(tmp_path) != original


def test_diagnostic_backend_lock_is_one_file_only(tmp_path):
    locks = read(stage.DATA / "backend.lock.json")
    assert list(locks["mini-parity"]) == ["ops/attention.py"]
    assert locks["measured"]["ops/attention.py"] == locks["stock"]["ops/attention.py"]
    assert locks["mini-parity"]["ops/attention.py"] != locks["stock"]["ops/attention.py"]
    with pytest.raises(ValueError, match="measured backend"):
        stage.assemble(tmp_path, mini_parity=True)
    assert not list(tmp_path.iterdir())


def test_graph_requires_original_target_log(tmp_path):
    simulate(tmp_path / "eager")
    graph = tmp_path / "graph"
    simulate(graph, "decode-graph")
    report = read(graph / "result.json")
    log = graph / "dspark-1/logs/server.log"
    log.write_text("| 8 | 8 | 0 | FULL | 63 |", encoding="utf-8")
    with pytest.raises(ValueError, match="FULL target"):
        spec_bench.verify_complete(graph, report, report["plan"], "decode-graph", tmp_path / "eager")


def test_tail_is_a_separate_diagnostic(tmp_path):
    path = tmp_path / "trace.json"
    save(
        path,
        dict(
            traceEvents=[
                dict(
                    cat="user_annotation",
                    name="execute_context_1(512)_generation_0(0)",
                    ph="X",
                    ts=0,
                    dur=10,
                ),
                dict(
                    cat="user_annotation",
                    name="execute_context_1(1)_generation_0(0)",
                    ph="X",
                    ts=10,
                    dur=10,
                ),
                dict(cat="runtime", name="hipGraphLaunch", ph="X", ts=12),
                dict(cat="kernel", name="attention", ph="X", ts=3, dur=5),
            ]
        ),
    )
    a = profile.trace_summary(path, "prefill", 513)
    b = dict(
        scheduled_steps=[dict(tokens=1, launches=1) for _ in range(127)],
        graph_launches=127,
        scheduled_replays=127,
    )
    phases = dict(prefill=a, decode=b)
    assert profile.one_token_tail(phases, {"1": 897}, 513, 128, 5)
    assert not profile.one_token_tail(phases, {"1": 889}, 513, 128, 5)
    assert not profile.one_token_tail(phases, {"1": 897}, 512, 128, 5)
    a["scheduled_steps"][0]["launches"] = 1
    a["scheduled_steps"][1]["launches"] = 0
    assert not profile.one_token_tail(phases, {"1": 897}, 513, 128, 5)


def test_strict_teacher_gate_recomputes_scores():
    prompt = list(range(2, 130))
    ids = list(range(16))
    data = dict(
        generated=dict(prompt_token_ids=prompt, token_ids=ids, logprobs=[0.0] * 16),
        stream=dict(prompt_token_ids=prompt, output_token_ids=ids.copy(), status="pass"),
        checks=[
            dict(
                token=t,
                teacher_top=t,
                position=t + 1,
                decode_logprob=0.0,
                teacher_logprob=-0.019,
                difference=0.019,
                passed=True,
            )
            for t in ids
        ],
    )
    assert parity_check.scores(data) == []
    data["checks"][1].update(teacher_logprob=-0.02, difference=0.02)
    data["checks"][5]["teacher_top"] = 9
    assert parity_check.scores(data) == [2, 6]
    data["stream"]["output_token_ids"][5] += 1
    with pytest.raises(ValueError, match="stream mismatch"):
        parity_check.scores(data)

@pytest.mark.parametrize("fault", ["ratio", "total", "position", "eager"])
def test_rederive_graph_rollup_and_bind_eager(tmp_path, fault):
    eager = tmp_path / "eager"
    graph = tmp_path / "graph"
    simulate(eager)
    simulate(graph, "decode-graph")
    report = read(graph / "result.json")
    if fault == "ratio":
        report["paired_decode_speedup"] += 1
    elif fault == "total":
        report["dspark"]["counters"]["accepted"] += 1
    elif fault == "position":
        report["dspark"]["acceptance_by_position"][6] = 1
    else:
        with (eager / "result.json").open("a") as f:
            f.write(" ")
    with pytest.raises(ValueError):
        spec_bench.verify_complete(graph, report, report["plan"], "decode-graph", eager)


@pytest.mark.parametrize("gap", [float("nan"), float("inf"), .10, .09999])
def test_isolation_strict_and_finite(gap):
    from cdna2 import isolation
    ref = dict(prompt_token_ids=[1], token_ids=[2], logprobs=[0.])
    actual = dict(ref, logprobs=[-gap])
    if gap in (.10, .09999):
        row = isolation.compare_continuations("slot", ref, actual)
        assert (row["verdict"] == "pass") == (gap < .10)
    else:
        with pytest.raises(ValueError):
            isolation.compare_continuations("slot", ref, actual)
