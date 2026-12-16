"""Offline checks for the native queue's plan, fixed controls and private exports."""

from copy import deepcopy
import json
from pathlib import Path, PurePosixPath
import runpy
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch
from zipfile import ZipFile

import pytest

from cdna2 import speculation
from cdna2.io import digest, read, rows, save, sha
from scripts import dspark_device as device, dspark_pair as pair
from scripts.mi210 import decode_profile, fake_decode, native

ROOT = Path(__file__).parents[3]
FIRST = "native-r3-c1-eager"


def fixed():
    return {name: dict(name=name, argv=["--proof-v2"] if name in ("smoke", "eager", "graph") else [])
            for name in device.PREREQUISITES}


def test_zero_job_is_serial_and_independent_of_native_gates():
    gates = fixed()
    for job in gates.values():
        job["needs"] = []
    gates["reasoning"].update(profile="mini-parity", seconds=1200, argv=[
        "bash", "scripts/rocm-python.sh", "--mini-response-policy", "reserve64",
        "tests/inkling_helpers/mini_probe.py", "--thinking-budgets"])
    for fast in (False, True):
        jobs = native.profile(gates, graph_only=True, fast_screen=fast, validate_best=fast)
        before = deepcopy(jobs)
        paired = native.with_zero(jobs)
        assert list(paired).index(native.ZERO) == list(jobs).index("reasoning") + 1
        zero = paired.pop(native.ZERO)
        assert list(paired.values()) == list(before.values()) == list(jobs.values())
        assert not any(native.ZERO in j["needs"] for j in paired.values())
        assert zero == dict(name=native.ZERO, needs=["reasoning"], profile="mini-parity", seconds=1200,
                            argv=["bash", "scripts/rocm-python.sh", "--mini-response-policy", "reserve64-zero",
                                  "tests/inkling_helpers/mini_probe.py", "--thinking-budgets"])
        with pytest.raises(ValueError):
            native.with_zero(native.with_zero(jobs))
    gates["reasoning"]["argv"].append("--decode-graph")
    paired = native.with_zero(gates)
    assert paired[native.ZERO]["argv"] == [*zero["argv"], "--decode-graph"]
    with pytest.raises(ValueError):
        native.with_zero(dict(gates, reasoning=dict(gates["reasoning"], argv=[*gates["reasoning"]["argv"], "--scores"])))
    gates["reasoning"]["argv"][3] = "reserve64-zero"
    with pytest.raises(ValueError):
        native.with_zero(gates)


def test_native_queue_preserves_fixed_jobs_and_chains_every_native_job():
    original = fixed()
    before = deepcopy(original)
    jobs = native.profile(original)
    assert original == before and list(jobs.values())[:18] == list(before.values())
    expected = list(before)
    for repeats, concurrency, batches in ((3, 1, 36), (3, 2, 18), (5, 1, 60), (5, 2, 30)):
        folder = f"native-r{repeats}-c{concurrency}"
        for suffix, mode in (("eager", "eager"), ("graph", "decode-graph")):
            name = folder + "-" + suffix
            job = jobs[name]
            assert job["name"] == name and job["needs"] == expected
            assert job["native"] == dict(folder=folder, mode=mode, concurrency=concurrency,
                                         repeats=repeats, measured_batches=batches)
            assert job["profile"] == "mini-parity" and job["seconds"] > 0
            assert job["argv"] == [
                "bash", "scripts/rocm-python.sh", "--native-study", "-m", "scripts.dspark_device",
                "--execute", "--inputs", "/native-inputs.json", "--controls", "/results",
                "--repeats", str(repeats), "--concurrency", str(concurrency),
                "--mode", mode, "--output", "/native/" + mode,
            ]
            expected.append(name)
    assert list(jobs) == expected + ["profile-ordinary", "profile-dspark"] and len(jobs) == 28
    for name, method in (("profile-ordinary", "none"), ("profile-dspark", "dspark")):
        job = jobs[name]
        assert job["needs"] == list(before) and job["seconds"] == 1800
        assert job["argv"] == ["bash", "scripts/rocm-python.sh", "--decode-profile", "-m",
                               "scripts.mi210.decode_profile", "--execute", "--method", method]
        assert job["decode_profile"] == dict(method=method, mode="decode-graph", concurrency=1,
                                               input_tokens=1024, output_tokens=128, block=4)


def test_graph_only_keeps_fixed_eager_and_both_independent_profiles():
    original = fixed()
    full = native.profile(original)
    jobs = native.profile(original, graph_only=True)
    expected = [name for name in full if not (name.startswith("native-") and name.endswith("-eager"))]
    assert list(jobs) == expected and len(jobs) == 24
    variants = []
    for name, job in jobs.items():
        if "native" not in job:
            assert job == full[name]
            continue
        baseline = deepcopy(full[name])
        baseline["needs"] = list(original) + variants
        baseline["argv"].insert(-2, "--graph-only")
        baseline["native"]["graph_only"] = True
        assert job == baseline and job["native"]["mode"] == "decode-graph"
        variants.append(name)
    assert variants == ["native-r3-c1-graph", "native-r3-c2-graph", "native-r5-c1-graph", "native-r5-c2-graph"]
    assert sum(jobs[name]["seconds"] for name in variants) == 220 * 60


@pytest.mark.parametrize("graph_only", [False, True])
@pytest.mark.parametrize("fault", ["missing", "order", "legacy", "no-eager"])
def test_native_queue_requires_whole_proof_v2(fault, graph_only):
    jobs = fixed()
    if fault == "missing":
        jobs.pop("reasoning")
    elif fault == "order":
        jobs["smoke"] = jobs.pop("smoke")
    elif fault == "no-eager":
        jobs.pop("eager")
    else:
        jobs["eager"]["argv"] = ["--method", "dspark"]
    with pytest.raises(ValueError, match="proof-v2"):
        native.profile(jobs, graph_only=graph_only)


def test_selection_binds_private_inputs_and_rejects_job_drift(tmp_path, monkeypatch):
    manifest = tmp_path / "configs/dspark-workloads.json"
    save(manifest, read(ROOT / "configs/dspark-workloads.json"))
    cases = {row["name"]: dict(manifest_sha256=sha(manifest), held_out=row.get("held_out", False),
                               input_ids=[i]) for i, row in enumerate(read(manifest))}
    path = tmp_path / "inputs.private.json"
    save(path, cases)
    save(tmp_path / "SHA256SUMS", {})
    monkeypatch.setattr(pair, "INPUT_SHA", sha(path))
    monkeypatch.setattr(pair, "CASES_SHA", digest(cases))
    r = NS(g=NS(S=tmp_path, SITE="site", PLAN_SHA="plan"), PROOF={"draft_proof": 2}, c=NS(),
           profile=lambda **_: fixed(), install=lambda **_: fixed())
    with patch.object(native.runpy, "run_path", return_value={"verify": lambda root: None}):
        plan = native.selection(r, path)
        reduced = native.selection(r, path, graph_only=True)
    assert "graph_only" not in plan and reduced["graph_only"] is True
    assert reduced["execution_authorized"] is False and reduced["native_plan"] != plan["native_plan"]
    assert reduced["native_plan"] == digest({k: v for k, v in reduced.items() if k != "native_plan"})
    assert reduced["reasoning_plan"] == plan["reasoning_plan"]
    assert reduced["jobs"] == list(native.profile(fixed(), graph_only=True).values())
    with pytest.raises(ValueError, match="jobs changed"):
        native.install(r, dict(reduced, jobs=plan["jobs"]))
    with pytest.raises(ValueError, match="jobs changed"):
        native.install(r, dict(plan, jobs=reduced["jobs"]))
    assert plan.pop("native_plan") == digest(plan)
    assert plan["execution_authorized"] is False and plan["native_proof"] == 3
    assert (plan["workloads"], plan["held_out"]) == (12, 2)
    assert "input_ids" not in json.dumps(plan) and path.name not in json.dumps(plan)
    plan["jobs"][-1]["needs"].remove("graph")
    with pytest.raises(ValueError, match="jobs changed"):
        native.install(r, plan)
    save(manifest, [])
    with pytest.raises(ValueError, match="manifest"):
        native.inputs(path, manifest)
    save(path, {})
    with pytest.raises(ValueError, match="locked"):
        native.inputs(path, manifest)


@pytest.mark.parametrize("action", ["watch", "queue"])
@pytest.mark.parametrize("graph_only,intuit", [(False, False), (True, False), (True, True)])
def test_services_refuse_a_different_reviewed_native_plan(tmp_path, monkeypatch, action, graph_only, intuit):
    # Mock the protection record and stop before any service can be installed.
    reviewed = dict(native_plan="full" if graph_only and not intuit else "graph-only", reasoning={}, reasoning_plan="proof")
    r = NS(c=NS(protect=lambda run: reviewed))
    monkeypatch.setitem(sys.modules, "reasoning", r)
    flags = (["--graph-only"] if graph_only else []) + (["--intuit"] if intuit else [])
    monkeypatch.setattr(sys, "argv", ["native.py", action, str(tmp_path), *flags])
    actual = dict(native_plan="intuit" if intuit else "graph-only" if graph_only else "full",
                  fixed={}, reasoning_plan="proof")
    with patch.object(native, "selection", return_value=actual) as select, patch.object(native, "install") as install:
        with pytest.raises(ValueError, match="Native plan drift"):
            native.main()
        select.assert_called_once_with(r, tmp_path.resolve() / "inputs.private.json",
                                       graph_only=graph_only, intuit=intuit)
        install.assert_not_called()


def test_fixed_controls_stable_across_native_jobs_and_sensitive_to_fixed_drift(tmp_path, monkeypatch):
    # Isolate admission and status binding from the separately tested per-engine validators.
    monkeypatch.setattr(device, "verify_reasoning", lambda base, detail: digest(detail))
    monkeypatch.setattr(device, "verify_smoke", lambda *args: None)
    monkeypatch.setattr(device.spec_bench, "verify_complete", lambda *args: None)
    state = {name: dict(state="pass", code=0, detail={}) for name in device.PREREQUISITES}
    for name in ("smoke", "eager", "graph"):
        smoke = name == "smoke"
        plan = dict(build="site", revision=device.dspark.REVISION, image=device.runtime()["stock_image"],
                    draft_evidence_version=2, methods=["none", "dspark"], locks={"dspark": {}},
                    smoke=smoke, blocks=1 if smoke else 5, warmups=0 if smoke else 3,
                    input_tokens=1024, output_tokens=128)
        save(tmp_path / name / "result.json", dict(plan=plan, gates_passed=True, greedy_parity=True,
                                                    dspark={"accepted_per_step": 1}, evidence={}))
    eager = tmp_path / "eager/result.json"
    state["eager"]["report"] = sha(eager)

    def controls():
        save(tmp_path / "status.json", state)
        return device.admission(tmp_path, "site", {}, require_v2=True)

    initial = controls()
    state[FIRST] = dict(state="pass", code=0)
    assert controls() == initial
    state["gpu"]["detail"] = {"count": 9}
    assert controls()["status"] != initial["status"]
    for row in (dict(state="blocked", code=0), dict(state="pass", code=False), dict(state="pass", code=1)):
        state["gpu"] = row
        with pytest.raises(ValueError, match="Blocked by gpu"):
            controls()
    state["gpu"] = dict(state="pass", code=0)
    save(eager, {})
    with pytest.raises(ValueError, match="Eager receipt changed"):
        controls()


@pytest.fixture
def exporter(tmp_path):
    plan = dict(execution_authorized=False, jobs=[])
    save(tmp_path / "plan.json", plan)
    save(tmp_path / "configs/dspark-workloads.json", read(ROOT / "configs/dspark-workloads.json"))
    with patch.dict(sys.modules, gates=NS(PLAN=plan, S=tmp_path, need=pair.require)):
        return NS(**runpy.run_path(str(ROOT / "scripts/mi210/exporter.py")))


def test_pack_exports_only_passed_native_summaries_and_checks_hashes(tmp_path, exporter):
    root = tmp_path / "results"
    path = root / "native-r3-c1/eager/result.json"
    secret = "private-label"
    arm = dict(ttft_s=1, decode_tps=2, total_s=3, peak_hbm_bytes=4, throughput_tps=5, prompt=secret)
    row = dict(mode="eager", engine=0, concurrency=1, lengths=[2], frames=[{"finish": "stop", "text": secret}],
               held_out=[False], inputs=[3], generated=2, accepted_per_step=1, counters={"steps": 1},
               none=arm, dspark=arm, output_token_ids=[71, 72])
    report = dict(source="synthetic", diagnostic=True, reference=digest("answers"), eager_sha256=None,
                  draft_proofs=[], evidence={secret: [71]}, pairs=[dict(row, workload=w) for w in ("lake", secret)])
    save(path, report)
    save(path.parent / "none-0/requests.jsonl", {"prompt": secret})
    save(root / "native-r3-c1/decode-graph/result.json", {"partial": secret})
    save(root / "status.json", {FIRST: dict(state="pass", code=0, detail=dict(report_sha256=sha(path))),
                                "native-r3-c1-graph": dict(state="failed", code=1)})
    archive = tmp_path / "export.zip"
    assert exporter.pack(root, archive) == exporter.verify(archive)
    with ZipFile(archive) as z:
        key = FIRST + "/result.json"
        assert set(z.namelist()) == {key, "SHA256SUMS.json", "index.json", "plan.json", "status.json"}
        assert json.loads(z.read("index.json"))["raw"][key] == sha(path)
        payload = z.read(key)
        assert secret.encode() not in payload and b"token_ids" not in payload and b"evidence" not in payload
        assert json.loads(payload)["pairs"][0]["workload"] == "lake"
    save(path, dict(report, reference=digest("changed")))
    with pytest.raises(ValueError, match="changed native report"):
        exporter.pack(root, tmp_path / "tamper.zip")
    assert not (tmp_path / "tamper.zip").exists()


def test_native_export_rejects_missing_passed_report(tmp_path, exporter):
    save(tmp_path / "status.json", {FIRST: dict(state="pass", code=0)})
    with pytest.raises(ValueError, match="missing or invalid native report"):
        list(exporter.native_reports(tmp_path))


@pytest.mark.parametrize("name,method,steps", [("profile-ordinary", "none", 127), ("profile-dspark", "dspark", 64)])
def test_separate_graph_profiles(tmp_path, exporter, monkeypatch, name, method, steps):
    base = tmp_path / "results"
    root = base / name
    root.mkdir(parents=True)
    engine = root / "engine"
    trial = fake_decode.simulate(root, method)
    monkeypatch.setattr(speculation, "Path", PurePosixPath)
    reference = rows(engine / "requests.jsonl")[0]
    report = decode_profile.analyse(engine, trial, reference)
    assert report["trace"]["synthetic"] and report["diagnostic"]
    assert report["target_replays"] == steps and report["trace"]["emitted"] == 127
    assert report["trace"]["scheduled_tokens"] == (512 if method == "dspark" else 127)
    if method == "dspark":
        assert report["live_draft_replays"] == 63 and report["counters"]["accepted"] == 63
    assert "paired_decode_speedup" not in report
    with pytest.raises(ValueError, match="greedy output"):
        decode_profile.analyse(engine, trial, dict(reference, output_token_ids=[0]*128))
    with pytest.raises(ValueError, match="Blocked by"):
        save(base / "status.json", {})
        decode_profile.check_profile(base, name, method, "site", {})
    result = root / "result.json"
    save(result, dict(report, source="synthetic"))
    save(base / "status.json", {name: dict(state="pass", code=0, detail=dict(report_sha256=sha(result)))})
    dest = tmp_path / "profile.zip"
    exporter.pack(base, dest)
    with ZipFile(dest) as archive:
        assert json.loads(archive.read(name + "/result.json")) == read(result)
        assert not any("engine/" in n or "trace.json" in n for n in archive.namelist())
    save(result, dict(report, source="device"))
    with pytest.raises(ValueError, match="changed profile"):
        exporter.pack(base, tmp_path / "changed.zip")
    save(engine / "capture.json", dict(block=4, log_offset=0, delay_iterations=3))
    with pytest.raises(ValueError, match="decode window"):
        decode_profile.analyse(engine, trial, reference)
