"""Native study boundaries, redaction and host-side vLLM interfaces."""

import json
import os
import runpy
import sys
from array import array
from pathlib import Path
from types import SimpleNamespace as NS
from contextlib import nullcontext
from unittest.mock import patch

import pytest

from cdna2 import dspark_observe as obs, traffic
from cdna2.io import digest, read, rows, save, save_rows, sha
from scripts import dspark_device as device, dspark_fake as fake, dspark_pair as pair

ROOT = Path(__file__).parents[3]


def exporter():
    with patch.dict(sys.modules, gates=NS(PLAN={"jobs": []}, S=ROOT, need=None)):
        return runpy.run_path(str(ROOT / "scripts/mi210/exporter.py"))["summarize"]


def manifest_cases():
    # The CPU tier ships no private tokenizer inputs or model weights.
    return {r["name"]: dict(input_ids=[i + 1] * (21 + i), max_tokens=r["max_tokens"],
                            eos=pair.EOS, held_out=r.get("held_out", False), tool=r.get("tool"),
                            tool_ids=[32], payload_ids=[44, 45])
            for i, r in enumerate(read(ROOT / "configs/dspark-workloads.json"))}


def test_native_log_waits_for_inherited_writer(tmp_path):
    if sys.platform != "linux":
        # The device driver runs on Linux. Exercise the busy and closed cases elsewhere.
        from unittest.mock import Mock
        lease = NS(F_SETLEASE=1, F_RDLCK=2, fcntl=Mock(side_effect=[BlockingIOError(), 0]))
        log = tmp_path / "server.log"
        log.write_bytes(b"first\n")
        with patch.dict(sys.modules, fcntl=lease):
            pair._wait_log_closed(log)
        assert lease.fcntl.call_count == 2
        return
    import subprocess
    log = tmp_path / "server.log"
    code = "import sys, time; sys.stdin.readline(); time.sleep(.25); print('last')"
    with log.open("wb") as writer:
        child = subprocess.Popen([sys.executable, "-B", "-c", code], stdin=subprocess.PIPE, stdout=writer)
    with child:
        try:
            with pytest.raises(TimeoutError):
                pair._wait_log_closed(log, timeout=.05)
            child.stdin.close()
            pair._wait_log_closed(log, timeout=5)
            assert log.read_bytes() == b"last\n"
        finally:
            if child.poll() is None:
                child.kill()


def test_native_log_timeout_prevents_result(tmp_path):
    root = tmp_path / "decode-graph"
    plan = dict(fake.plan(tmp_path, root.name, fake.synthetic(), 2), graph_only=True)
    driver = fake.Fake()
    driver.source = "device"
    with (patch.object(pair, "cohorts", return_value=pair.cohorts(plan)),
          patch.object(pair, "_wait_log_closed", side_effect=TimeoutError) as barrier,
          pytest.raises(TimeoutError)):
        pair.run(root, dict(plan, source="device"), driver)
    barrier.assert_called_once_with(root / "none-0/logs/server.log")
    assert not (root / "result.json").exists()


def test_native_log_append_after_seal_is_still_rejected(tmp_path):
    root = tmp_path / "decode-graph"
    plan = dict(fake.plan(tmp_path, root.name, fake.synthetic(), 2), graph_only=True)
    with patch.object(pair, "_wait_log_closed") as barrier:
        pair.run(root, plan, fake.Fake())
    barrier.assert_not_called()
    with (root / "none-1/logs/server.log").open("ab") as log:
        log.write(b"late shutdown message\n")
    with pytest.raises(ValueError, match="Evidence changed"):
        pair.verify(root, graph_only=True)


@pytest.mark.parametrize("n", [1, 2, 4, 16])
@pytest.mark.parametrize("repeats", [3, 5])
def test_native_plan(tmp_path, n, repeats):
    cases = manifest_cases()
    plan = fake.plan(tmp_path, "eager", cases, n, repeats)
    groups = pair.cohorts(plan)
    measured = groups[3:]
    assert len(measured) == ((12 + n - 1) // n) * repeats
    assert all(len(g) == 1 and not cases[g[0]]["held_out"] for g in groups[:3])
    assert all(len(g) == n for g in measured)
    assert {k for g in measured for k in g} == cases.keys()
    with pytest.raises(ValueError, match="locked"):
        pair.cohorts(dict(plan, source="device", inputs_sha256=pair.INPUT_SHA, cases_sha256=digest(cases)))
    with pytest.raises(ValueError):
        pair.cohorts(dict(plan, repeats=6))


def test_five_repeat_native_export_and_privacy(tmp_path):
    plan = fake.plan(tmp_path, "eager", manifest_cases(), 1, 5)
    root = tmp_path / "eager"
    report = pair.run(root, plan, fake.Fake())
    assert len(report["pairs"]) == 120
    assert len(report["draft_proofs"]) == 2
    for proof in report["draft_proofs"]:
        assert proof["requests"] == 8 + 3 + 60
        assert proof["by_phase"]["measured-59"]["max_live_batch"] == 1
    summarize = exporter()
    result = json.loads(summarize(root / "result.json"))
    assert result["source"] == "synthetic" and result["diagnostic"]
    assert result["draft_proofs"] == report["draft_proofs"]
    assert "evidence" not in result and "input_ids" not in str(result)
    assert {r["workload"] for r in result["pairs"]} == plan["cases"].keys()
    assert sum(r["held_out"][0] for r in result["pairs"]) == 20
    for name in (obs.SCHEDULE, obs.WORKER):
        path = root / "dspark-0" / name
        private = rows(path)
        assert private[-1]["phase"] == "measured-59"
        with pytest.raises(ValueError, match="phase"):
            obs.summary(private[-1])  # v2 remains bounded to its original five measurements.
        safe = summarize(path)
        assert b"measured-59" in safe and b"emitted_sha256" not in safe
        assert b"token_ids" not in safe
        for label in ("measured-60", "measured-01", "measured--1"):
            with pytest.raises(ValueError, match="phase"):
                obs.summary(dict(private[-1], phase=label), native=True)
    out = root / "dspark-0"
    obs.wait_for_returns(out, "measured-59", timeout=0, native_size=1)
    with pytest.raises(ValueError, match="Incomplete"):
        obs.wait_for_returns(out, "measured-59", timeout=0, native_size=2)
    save_rows(out / obs.SCHEDULE, rows(out / obs.SCHEDULE)[:-1])
    with pytest.raises(ValueError, match="Incomplete"):
        obs.wait_for_returns(out, "measured-59", timeout=0, native_size=1)


def test_graph_dispatch_binds_measured_replay(tmp_path):
    fake.rehearse(tmp_path, fake.synthetic(), n=2)
    root = tmp_path / "decode-graph"
    for mode in pair.MODES:
        for name in ("plan.json", "result.json"):
            assert "graph_only" not in read(tmp_path / mode / name)
    assert read(root / "result.json")["eager_sha256"] == digest(read(tmp_path / "eager/result.json"))
    with pytest.raises(ValueError, match="graph-only"):
        pair.verify(root, graph_only=True)
    path = root / "dspark-1/dispatch.json"
    dispatch = read(path)
    assert dispatch["graph_replay_verified"] and dispatch["full_graph_counts"]["16"] > 0
    dispatch["full_graph_counts"]["16"] += 1
    save(path, dispatch)
    with pytest.raises(ValueError, match="graph receipt"):
        pair.verify(root)


def test_graph_only_requires_opt_in_and_binds_result(tmp_path):
    root = tmp_path / "decode-graph"
    plan = fake.plan(tmp_path, root.name, fake.synthetic(), 2)
    with pytest.raises(FileNotFoundError):
        pair.run(root, plan, fake.Fake())
    assert not root.exists()
    report = pair.run(root, dict(plan, graph_only=True), fake.Fake())
    assert not (tmp_path / "eager").exists()
    assert report["graph_only"] is True and report["eager_sha256"] is None
    assert len(report["pairs"]) == 4 and len(report["draft_proofs"]) == 2
    assert pair.verify(root, graph_only=True) == report
    with pytest.raises(ValueError, match="graph-only"):
        pair.verify(root)
    with pytest.raises(ValueError, match="graph-only"):
        pair.verify(root, graph_only=1)
    for altered in (dict(report, graph_only=1), dict(report, eager_sha256="forged")):
        save(root / "result.json", altered)
        with pytest.raises(ValueError, match="Evidence changed"):
            pair.verify(root, graph_only=True)


@pytest.mark.parametrize("fault,reason", [("ids", "mismatch"), ("target", "graph window")])
def test_graph_only_keeps_arm_parity_and_replay(tmp_path, fault, reason):
    root = tmp_path / "decode-graph"
    plan = fake.plan(tmp_path, root.name, fake.synthetic(), 1)
    with pytest.raises(ValueError, match=reason):
        pair.run(root, dict(plan, graph_only=True), fake.Fake(fault))
    assert not (root / "result.json").exists()


def test_graph_only_rejects_invalid_plans(tmp_path):
    plan = fake.plan(tmp_path, "decode-graph", fake.synthetic(), 1)
    for value in (False, 0, 1, None, "yes"):
        with pytest.raises(ValueError, match="graph-only"):
            pair.cohorts(dict(plan, graph_only=value))
    eager = dict(plan, mode="eager", graph_only=True)
    for invalid in (eager, dict(plan, graph_only=True, probe=True)):
        with pytest.raises(ValueError, match="graph-only"):
            pair.cohorts(invalid)
    with pytest.raises(ValueError, match="probe"):
        device.cache_probe(tmp_path / "probe", eager, fake.Fake())
    for options in ([], ["--mode", "decode-graph", "--probe"]):
        with patch.object(sys, "argv", ["device", "--graph-only", *options]), pytest.raises(
                ValueError, match="graph-only"):
            device.main()


@pytest.mark.parametrize("options", [[], ["--graph-only"]])
def test_graph_only_cli_preserves_fixed_gates(options, capsys):
    argv = ["device", "--mode", "decode-graph", *options]
    with patch.object(sys, "argv", argv):
        device.main()
    dry = json.loads(capsys.readouterr().out)
    assert dry["execute"] is False and dry["required_fixed_proof"] == 2 and dry["native_proof"] == 3
    assert {"smoke", "eager", "graph"} <= set(dry["prerequisites"])
    with (patch.object(sys, "argv", argv + ["--execute", "--controls", "fixed", "--inputs", "locked",
                                          "--output", "decode-graph"]),
          patch.object(device, "sha", return_value=pair.INPUT_SHA),
          patch.object(device, "checkpoint_check", return_value=[]),
          patch.object(device.bench, "build_identity", return_value={"build_sha256": "site"}),
          patch.object(device.dspark, "verify_draft", return_value={}),
          patch.object(device, "admission", return_value={"graph": "fixed"}) as admit,
          patch.object(device, "read", return_value=manifest_cases()),
          patch.object(device, "check_version", return_value="0.35.0"),
          patch.object(pair, "run") as run):
        device.main()
    admit.assert_called_once_with(Path("fixed"), "site", {}, require_v2=True)
    plan = run.call_args.args[1]
    assert plan["controls"] == {"graph": "fixed"}
    for item in (dry, plan):
        if options:
            assert item["graph_only"] is True
        else:
            assert "graph_only" not in item


def test_native_engine_has_private_compiler_cache(tmp_path, monkeypatch):
    worker = dict(site_sha256="site", device_name="MI210", rocr="0", fusion_enabled=False)
    cfg = {"build_sha256": "site"}
    monkeypatch.setattr(device.spec_bench, "memory", lambda out: nullcontext())
    monkeypatch.setattr(device.serve, "serving", lambda *a, **kw: nullcontext(dict(workers=[worker])))
    monkeypatch.setenv("TRITON_CACHE_DIR", "/shared")
    roots = set()
    for i in (0, 1):
        with device.Device().engine(cfg, tmp_path, i):
            root = Path(os.environ["TRITON_CACHE_DIR"]).parent
            assert root.exists() and root not in roots
            assert all(Path(os.environ[k]).parent == root for k in ("VLLM_CACHE_ROOT", "TORCHINDUCTOR_CACHE_DIR"))
            roots.add(root)
        assert not root.exists() and os.environ["TRITON_CACHE_DIR"] == "/shared"


def test_admission_uses_final_status_and_requires_v2(tmp_path):
    state = {job: dict(state="pass", code=0, detail={}) for job in device.PREREQUISITES}
    results = tmp_path / "results"
    save(results / "eager/result.json", {})
    state["eager"]["report"] = sha(results / "eager/result.json")
    save(results / "status.json", state)
    save(results / "smoke/result.json", {"plan": {"draft_evidence_version": 1}})
    with patch.object(device, "verify_reasoning", return_value="checked") as verify:
        with pytest.raises(ValueError, match="original paired gate"):
            device.admission(results, "build", {}, require_v2=True)
        verify.assert_called_once_with(results, {})
    state.pop("graph")
    save(results / "status.json", state)
    with pytest.raises(ValueError, match="Blocked by graph"):
        device.admission(results, "build", {})


def test_scheduler_token_buffer_hashes_match_clients(tmp_path, monkeypatch):
    # vLLM 0.35 uses an array-backed TokenBuffer at runtime, typed as a list.
    req = NS(req_id="r", num_computed_tokens=0, prompt_token_ids=array("i", [11, 21]))
    batch = NS(num_scheduled_tokens={"r": 2}, preempted_req_ids=set(), scheduled_new_reqs=[req],
               scheduled_cached_reqs=NS(req_ids=[], num_computed_tokens=[]))

    class Scheduler:
        def schedule(self):
            return batch

    modules = {"vllm.v1.core.sched.scheduler": NS(Scheduler=Scheduler),
               "vllm.v1.core.block_pool": NS(BlockPool=NS(_maybe_evict_cached_block=None)),
               "vllm.v1.worker.gpu.model_runner": NS(GPUModelRunner=NS(initialize_kv_cache=None))}
    monkeypatch.setenv("CDNA2_EVIDENCE_DIR", str(tmp_path))
    scheduler = Scheduler()
    scheduler.kv_cache_manager = NS(block_pool=NS(get_num_free_blocks=lambda: 3))
    with patch.dict(sys.modules, modules):
        traffic.instrument()
        assert scheduler.schedule() is batch
    assert rows(tmp_path / "schedule.jsonl")[0]["new"] == {"r": digest([11, 21])}
