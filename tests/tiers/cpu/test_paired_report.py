"""Synthetic paired-report checks. No GPU, server, real run evidence or benchmark qualification."""

import contextlib
import io
import json
import runpy
import shutil
from statistics import median
import sys
import time
from types import SimpleNamespace

import pytest

from cdna2 import spec_bench
from cdna2.io import digest, read, rows, save, save_rows, sha
from cdna2.models import ROOT
from scripts import paired_report as report

FAKE = runpy.run_path(str(ROOT / "scripts/dspark-rehearse.py"))["fake"]
SITE = digest("synthetic-report")


def bind(run):
    state = read(run / "status.json")
    for job in report.JOBS:
        root = run / "results" / job
        data = read(root / "result.json")
        data["evidence"] = spec_bench.evidence(root)
        if job == "graph":
            data["eager_sha256"] = state["eager"]["report"]
        save(root / "result.json", data)
        if job == "eager":
            state[job]["report"] = sha(root / "result.json")
        state[job]["log"] = sha(run / "logs" / (job + ".log"))
    save(run / "status.json", state)
    save(run / "results/status.json", state)


@pytest.fixture(scope="module")
def simulated(tmp_path_factory):
    run = tmp_path_factory.mktemp("synthetic")
    base = run / "results"
    base.mkdir()
    (run / "logs").mkdir()
    state = {}
    for job in report.device.PREREQUISITES:
        start = time.time()
        stream = io.StringIO()
        if job in report.JOBS:
            root = base / job
            smoke = job == "smoke"
            mode = "decode-graph" if job == "graph" else "eager"
            with contextlib.redirect_stdout(stream):
                FAKE(root, mode, method="dspark", smoke=smoke)
            data = read(root / "result.json")
        log = run / "logs" / (job + ".log")
        log.write_text(stream.getvalue())
        state[job] = dict(state="pass", code=0, start=start, end=time.time(), log=sha(log), detail={})
        if job in report.JOBS:
            state[job]["detail"] = dict(paired_ratio=data["paired_decode_speedup"])
    for job in report.JOBS:
        root = base / job
        data = read(root / "result.json")
        order = report.ORDER[:2] if job == "smoke" else report.ORDER
        data["plan"]["build"] = SITE
        # The rehearsal's zero-based fake times are per request. Give each its own serial window.
        for method, index in order:
            path = root / f"{method}-{index}"
            for name in ("trial", "dispatch"):
                target = path / (name + ".json")
                save(target, dict(read(target), build_sha256=SITE))
            for name in ("warmups.jsonl", "requests.jsonl"):
                if not (path / name).exists():
                    continue
                series = rows(path / name)
                for row in series:
                    offset = 100 * (row["block"] + 3)
                    for key in ("start", "first", "last", "end"):
                        row[key] += offset
                    if row["block"] < 0:
                        row["first"] += .5
                        row["last"] += .5
                        row["ttft_s"] += .5
                save_rows(path / name, series)
        save(root / "result.json", data)
    save(run / "status.json", state)
    (run / "complete").touch()
    bind(run)
    return run


@pytest.fixture
def run(simulated, tmp_path, monkeypatch):
    # Reuse the real harness acceptance/graph/recovery code, with only the unrelated
    # reasoning gate and unavailable hardware/tokenizer inputs stubbed in this fixture.
    monkeypatch.setattr(report.device, "verify_reasoning", lambda *args: digest("synthetic"))
    monkeypatch.setattr(report, "MTP", {})
    prompts = tuple(digest(rows(simulated / f"results/eager/none-{i}/requests.jsonl")[0]["prompt_token_ids"])
                    for i in range(2))
    monkeypatch.setattr(report, "PROMPTS", prompts)
    return shutil.copytree(simulated, tmp_path / "synthetic")


def export(run, monkeypatch):
    plan = dict(sites={"mini-parity": SITE}, jobs=[dict(name=n, argv=[]) for n in report.device.PREREQUISITES])
    save(run / "plan.json", plan)
    monkeypatch.setitem(sys.modules, "gates", SimpleNamespace(PLAN=plan, S=run, need=report.need))
    packer = runpy.run_path(str(ROOT / "scripts/mi210/exporter.py"))
    dest = run / "final.zip"
    packer["pack"](run / "results", dest)
    return dest


def test_verified_raw_and_redacted_metrics(run, monkeypatch, capsys):
    assert report.main(["raw", str(run), "--build", SITE]) == 0
    public = capsys.readouterr().out
    data = json.loads(public)
    assert data["cross_mode_parity"] and data["diagnostic"]
    assert "recovery" in data["smoke"] and "speedup" not in json.dumps(data["smoke"])
    for key in ("start_id", "prompt_token_ids", "output_token_ids", "logprobs", "worker-", "fake", str(run)):
        assert key not in public
    for mode, result in data["modes"].items():
        a, b = result["none"], result["dspark"]
        assert a["timed"] == b["timed"] == 10
        assert result["identical_warmups"] == a["warmups_excluded"] == b["warmups_excluded"] == 6
        assert result["recovery_starts"] == 4 and result["both_slot_orders"] and result["suffix_recovered"]
        assert a["median_decode_tps"] == 5 and b["median_decode_tps"] == 10
        assert b["median_ttft_s"] == 1 and a["median_total_s"] == 28 and b["peak_hbm_bytes"] == 9999
        assert result["paired_decode_speedup"] == 2
        assert b["counters"]["proposed"] == 2240 and b["counters"]["accepted"] == 960
        assert b["acceptance_by_position"] == [1, .75, .5, .375, .25, .125, 0]
        for replay in b["replay_by_start"]:
            assert replay["live_serial_calls"]["measured-0"] == 33
            assert replay["live_serial_calls"]["warmup-1"] == 33
            if mode == "decode-graph":
                assert replay["full_width"] == 8 and replay["full_count"] >= replay["minimum"]
                assert a["replay_by_start"][0]["full_width"] == 1
    archive = export(run, monkeypatch)
    path = run / "summary.json"
    save(path, data)
    assert report.check(archive, path, SITE) == data
    data["modes"]["eager"]["dspark"]["median_ttft_s"] += .1
    save(path, data)
    assert report.main(["check", str(archive), str(path), "--build", SITE]) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "refused"
    archive.with_suffix(".zip.sha256").write_text("bad")
    with pytest.raises(report.Refusal):
        report.check(archive, path, SITE)


@pytest.mark.parametrize("fault", ["order", "overlap", "admission", "build", "ttft", "total", "rate", "peak",
                                   "position", "counters", "fallback", "missing", "graph", "recovery", "warmup",
                                   "start", "memory", "phase", "smoke", "coverage", "prompt", "log"])
def test_refusal_has_no_metrics_or_paths(run, capsys, monkeypatch, fault):
    graph = run / "results/graph"
    arm = graph / "dspark-0"
    data = read(graph / "result.json")
    if fault == "order":
        log = run / "logs/graph.log"
        log.write_text(log.read_text().replace("Starting none", "Starting wrong"))
    elif fault == "overlap":
        requests = rows(arm / "requests.jsonl")
        requests[1].update(requests[0], block=1)
        save_rows(arm / "requests.jsonl", requests)
    elif fault == "admission":
        state = read(run / "status.json")
        state["reasoning"]["state"] = "failed"
        save(run / "status.json", state)
    elif fault == "build":
        data["plan"]["build"] = "e"*64
    elif fault in ("ttft", "total", "rate", "peak"):
        key = dict(ttft="median_ttft_s", total="median_total_s", rate="median_decode_tps", peak="peak_hbm_bytes")
        data["none"][key[fault]] += 1
    elif fault == "position":
        data["dspark"]["acceptance_by_position"][2] = 0
    elif fault == "counters":
        (arm / "after.prom").write_text("secret evidence")
    elif fault == "fallback":
        calls = rows(arm / "draft-calls.jsonl")
        calls[-1]["execution"] = "eager"
        save_rows(arm / "draft-calls.jsonl", calls)
    elif fault == "missing":
        (arm / "worker-0.json").unlink()
    elif fault == "graph":
        (arm / "logs/server.log").write_text("no graph evidence")
    elif fault == "recovery":
        item = read(arm / "isolation.json")
        item["checks"][-1]["observed"]["token_ids"][0] += 1
        save(arm / "isolation.json", item)
    elif fault == "warmup":
        requests = rows(arm / "warmups.jsonl")
        requests[0]["output_token_ids"][0] += 1
        save_rows(arm / "warmups.jsonl", requests)
    elif fault == "start":
        data["none"]["starts"][0]["start_id"] = "repeated"
    elif fault == "memory":
        save_rows(arm / "hbm.jsonl", [])
    elif fault == "phase":
        save(arm / "draft-verification.json", {})
    elif fault == "smoke":
        smoke = run / "results/smoke/result.json"
        save(smoke, dict(read(smoke), paired_decode_speedup=1.1))
    elif fault == "coverage":
        (run / "complete").unlink()
    elif fault == "prompt":
        monkeypatch.setattr(report, "PROMPTS", ("a"*64, "b"*64))
    save(graph / "result.json", data)
    bind(run)
    if fault == "log":
        (run / "logs/graph.log").write_text("secret evidence")
    assert report.main(["raw", str(run), "--build", SITE]) == 1
    output = capsys.readouterr().out
    assert set(json.loads(output)) == {"status", "reason"}
    assert json.loads(output)["status"] == "refused" and str(run) not in output and "secret" not in output

def test_paired_ratio_is_not_ratio_of_medians(run):
    state = read(run / "status.json")
    dt = dict(none=[.05, .07, .11, .12, .2], dspark=[.02, .07, .02, .1, .09])
    ratio = median(a/b for a, b in zip(dt["none"], dt["dspark"]))
    assert ratio != median(dt["none"]) / median(dt["dspark"])
    for phase in ("eager", "graph"):
        p = run / "results" / phase
        result = read(p / "result.json")
        for arm in report.METHODS:
            for i in range(2):
                path = p / f"{arm}-{i}/requests.jsonl"
                data = rows(path)
                for row, value in zip(data, dt[arm], strict=True):
                    row.update(tpot_s=value, last=row["first"] + 127*value)
                save_rows(path, data)
            result[arm]["median_decode_tps"] = median(1/value for value in dt[arm])
        result["paired_decode_speedup"] = result["dspark"]["paired_decode_speedup"] = ratio
        state[phase]["detail"]["paired_ratio"] = ratio
        save(p / "result.json", result)
    save(run / "status.json", state)
    bind(run)
    summary = report.raw(run, SITE)
    assert all(x["paired_decode_speedup"] == ratio for x in summary["modes"].values())


def observed_stream(mode="decode-graph", blocks=5):
    """Small post-verifier fixtures. Raw eligibility and owner lifecycle have separate coverage."""
    calls, workers, schedule, legacy = [], [], [], []
    groups, accepted = {}, []
    phases = ["recovery"] + ([] if blocks == 1 else ["warmup-3", "warmup-2", "warmup-1"])
    phases += [f"measured-{i}" for i in range(blocks)]
    fingerprint = digest("start")
    calls.append(dict(phase="startup", seq=0, query_width=8, execution="eager"))
    workers.append(dict(phase="startup", seq=0, start_sha256=fingerprint, execution="eager"))
    for phase in phases:
        serial = 0
        # K=0 prefill, K=7 prefill, one live verification plus a K=0 terminal or retired tail.
        for step in range(4):
            seq = len(calls)
            width = 512 if step < 2 else 8
            inc = 7 if step >= 2 else 0
            retired = step == 3 and phase != "measured-0"
            k = 0 if step == 0 or (step == 3 and not retired) else 7
            if k == 0:
                legacy.append(seq)
            execution = mode if k else None
            graph = execution == "decode-graph"
            counts = dict(width=width, incoming=inc, computed=512*step, prompt_tokens=1024,
                          owner_sha256=digest(phase))
            calls.append(dict(seq=seq, phase=phase, query_width=8, width=width, execution=execution,
                              scheduled=[width], num_reqs=1, draft_tokens=inc, has_prefill=inc == 0,
                              decode_graph_eligible=inc > 0))
            offset = 8 if graph else 0
            workers.append(dict(seq=seq, start_sha256=fingerprint, phase=phase, execution=execution,
                                generations=int(execution == "eager"), graph_reqs=int(graph), replays=int(graph),
                                slots=[counts], requested_steps=k, storage=[[offset, width]] if width > offset else []))
            before = dict(counts, unused=k == 0, intermediate=step == 0, cap_guaranteed=step == 3 and not retired)
            identity = dict(seq=seq-1, start_sha256=fingerprint, phase=phase)
            schedule.append(dict(identity, returned=False, slots=[before], preempted=False, configured_steps=7,
                                 skip_drafts=k == 0))
            sampled = (2 if step == 2 else 8) if inc else int(step == 1)
            after = dict(owner_sha256=counts["owner_sha256"], sampled=sampled, proposed=inc, verified=inc,
                         retired=retired, finish="length" if step == 3 else None)
            schedule.append(dict(identity, returned=True, slots=[after]))
            if inc and not retired:
                serial += int(k == 7)
                if phase.startswith("measured-"):
                    accepted.append(sampled-1)
        groups[phase] = {"serial/" + mode: serial}
    stats = dict(steps=len(accepted), proposed=7*len(accepted), verified=7*len(accepted), accepted=sum(accepted),
                 **{f"pos{i}": sum(n > i for n in accepted) for i in range(7)})
    receipt = dict(version=2, steps=len(accepted), mode=mode, proof_sha256=digest("verified"), measured_serial=blocks,
                   measured_terminal=1, legacy_refusals=legacy, by_phase=groups)
    return receipt, calls, workers, schedule, mode, blocks, stats


@pytest.mark.parametrize("mode,blocks", [("eager", 1), ("eager", 5), ("decode-graph", 5)])
def test_v2_terminal_context_and_retired_are_distinct(mode, blocks):
    proof = observed_stream(mode, blocks)
    summary = report.observed_counts(*proof)
    assert summary["evidence_version"] == 2
    assert summary["live_serial_calls"]["measured-0"] == summary["terminal_verifications"]["measured-0"] == 1
    assert summary["legacy_refusals"] == summary["context_only"] + 1
    assert summary["retired_only"] == summary["retired_slots"] == (1 if blocks == 1 else 8)
    assert summary["measured_target_submissions"] == 2*blocks
    if mode == "decode-graph":
        for count in (2*blocks - 1, 2*blocks + 1, 2*blocks):
            graph = dict(full_counts={"8": count}, minimum=proof[-1]["steps"], target_width=8)
            dispatch = dict(graph_replay_verified=True, full_graph_counts=graph["full_counts"])
            if count == 2*blocks:
                report.target_replay(graph, dispatch, summary, True, blocks, proof[-1])
                assert summary["exact_target_count"] and summary["full_count"] == count
            else:
                with pytest.raises(report.Refusal, match="measured FULL"):
                    report.target_replay(graph, dispatch, summary, True, blocks, proof[-1])


@pytest.mark.parametrize("fault", ["undrained", "late", "callback", "fallback", "unearned", "terminal", "counter",
                                   "legacy", "phase", "geometry", "storage", "retired", "zero", "unversioned"])
def test_v2_rejects_incomplete_or_misattributed_work(fault):
    proof = observed_stream()
    receipt, calls, workers, schedule, mode, blocks, counters = proof
    if fault == "undrained":
        schedule.pop()
    elif fault == "late":
        schedule[-1]["phase"] = "measured-0"
    elif fault == "callback":
        workers[-2]["replays"] = 0
    elif fault == "fallback":
        calls[-2]["execution"] = workers[-2]["execution"] = "eager"
        workers[-2].update(replays=0, graph_reqs=0, generations=1, storage=[[0, 8]])
    elif fault == "unearned":
        receipt["measured_serial"] += 1
    elif fault == "terminal":
        receipt["measured_terminal"] = 0
    elif fault == "counter":
        counters["pos6"] = 0
    elif fault == "legacy":
        receipt["legacy_refusals"].pop()
    elif fault == "phase":
        calls[-2]["phase"] = "recovery"
    elif fault == "geometry":
        workers[-2]["slots"][0]["incoming"] = 0
    elif fault == "storage":
        workers[-4]["storage"] = []
    elif fault == "retired":
        schedule[-1]["slots"][0]["retired"] = False
    elif fault == "zero":
        schedule[-8]["slots"][0]["unused"] = False
    elif fault == "unversioned":
        with pytest.raises(report.Refusal, match="unversioned"):
            report.draft_counts(receipt, calls, mode, blocks, counters["steps"])
        return
    with pytest.raises(report.Refusal):
        report.observed_counts(*proof)


def test_stock_post_drain_full_rows(tmp_path):
    previous = b"| 1 | 1 | 0 | FULL | 88 |\n"
    post = b"| 8 | 8 | 0 | FULL | 10 |\n| 8 | 8 | 0 | CUDAGraphMode.FULL | 7 |\n"
    (tmp_path / "logs").mkdir()
    log = tmp_path / "logs/server.log"
    log.write_bytes(previous + post)
    save(tmp_path / "graphs.json", dict(log_offset=len(previous), full_counts={"8": 17}))
    report.verify_graph_log(tmp_path, 8)
    for bad in (post.replace(b" 7 ", b" 6 "), post.replace(b" 8 | 0 ", b" 16 | 8 "), previous + post, b""):
        log.write_bytes(previous + bad)
        with pytest.raises(report.Refusal):
            report.verify_graph_log(tmp_path, 8)
