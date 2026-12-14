"""Graph-only receipts stay distinct from paired native runs through export and replay."""

import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import pytest

from cdna2.io import digest, read, save, sha
from scripts.dspark_pair import require

ROOT = Path(__file__).parents[3]
GRAPH = "native-r3-c1-graph"
EAGER = "native-r3-c1-eager"
MEMBER = GRAPH + "/result.json"


@pytest.fixture
def exporter(tmp_path):
    plan = dict(execution_authorized=False, jobs=[])
    save(tmp_path / "plan.json", plan)
    save(tmp_path / "configs/dspark-workloads.json", read(ROOT / "configs/dspark-workloads.json"))
    gates = SimpleNamespace(PLAN=plan, S=tmp_path, need=require)
    with patch.dict(sys.modules, gates=gates):
        return SimpleNamespace(**runpy.run_path(str(ROOT / "scripts/mi210/exporter.py")))


def report(mode="decode-graph", *, graph_only=True, eager=None):
    arm = dict(ttft_s=1, decode_tps=2, total_s=3, peak_hbm_bytes=4, throughput_tps=5)
    pair = dict(workload="lake", mode=mode, engine=0, concurrency=1, lengths=[2], inputs=[21],
                frames=[dict(finish="stop")], held_out=[False], generated=2, accepted_per_step=1,
                counters=dict(steps=1), none=arm, dspark=arm, input_ids=[99])
    proof = dict(version=3, mode=mode, requests=47, retired_slots=0, measured_steps=36,
                 proof_sha256=digest("proof"), by_phase={"measured-35": {"serial": 1}})
    return dict(source="synthetic", diagnostic=True, reference=digest("outputs"), eager_sha256=eager,
                pairs=[pair], draft_proofs=[proof], evidence={"private": 99},
                **({"graph_only": True} if graph_only else {}))


def store(base, name, data, **detail):
    if name.startswith("native-"):
        folder, suffix = name.rsplit("-", 1)
        folder = base / folder / ("eager" if suffix == "eager" else "decode-graph")
    else:
        folder = base / name
    path = folder / "result.json"
    save(path, data)
    status = base / "status.json"
    state = read(status) if status.exists() else {}
    state[name] = dict(state="pass", code=0, detail=dict(native_plan=digest("plan"),
                                                      report_sha256=sha(path), **detail))
    save(status, state)


def test_only_native_graph_summary_and_status_get_marker(tmp_path, exporter):
    base = tmp_path / "results"
    store(base, GRAPH, report(), graph_only=True, mode="decode-graph")
    store(base, "profile-ordinary", dict(source="synthetic", diagnostic=True, method="none",
                                         trace=dict(synthetic=True, method="none")))
    path = tmp_path / "graph.zip"
    assert exporter.pack(base, path) == exporter.verify(path)
    with ZipFile(path) as z:
        summary = json.loads(z.read(MEMBER))
        state = json.loads(z.read("status.json"))
        assert summary["graph_only"] is state[GRAPH]["detail"]["graph_only"] is True
        assert summary["eager_sha256"] is None and EAGER + "/result.json" not in z.namelist()
        assert "graph_only" not in state["profile-ordinary"]["detail"]
        assert "graph_only" not in json.loads(z.read("profile-ordinary/result.json"))
        assert b"input_ids" not in z.read(MEMBER) and b"private" not in z.read(MEMBER)


def test_full_native_archive_keeps_eager_digest_without_marker(tmp_path, exporter):
    base = tmp_path / "results"
    first = report("eager", graph_only=False)
    store(base, EAGER, first, mode="eager")
    store(base, GRAPH, report(graph_only=False, eager=digest(first)), mode="decode-graph")
    path = tmp_path / "full.zip"
    exporter.pack(base, path)
    with ZipFile(path) as z:
        assert json.loads(z.read(MEMBER))["eager_sha256"] == digest(first)
        assert all(b"graph_only" not in z.read(n) for n in z.namelist())


@pytest.mark.parametrize("marker", [False, None, 1, "true"])
def test_non_boolean_or_disabled_marker_refused(exporter, marker):
    with pytest.raises(ValueError, match="graph-only"):
        exporter.native_summary(dict(report(), graph_only=marker))


@pytest.mark.parametrize("fault", ["no_status_marker", "numeric_status_marker", "no_result_marker",
                                   "mixed_plan", "eager_job", "eager_binding", "eager_mode", "proof_mode"])
def test_invalid_native_binding_fails_before_writing(tmp_path, exporter, fault):
    base = tmp_path / "results"
    data = report()
    detail = dict(mode="decode-graph", graph_only=True)
    if fault == "no_status_marker":
        del detail["graph_only"]
    elif fault == "numeric_status_marker":
        detail["graph_only"] = 1
    elif fault == "no_result_marker":
        del data["graph_only"]
    elif fault == "mixed_plan":
        store(base, EAGER, report("eager", graph_only=False))
    elif fault == "eager_binding":
        data["eager_sha256"] = digest("eager")
    elif fault == "eager_mode":
        data = report("eager")
    elif fault == "proof_mode":
        data["draft_proofs"][0]["mode"] = "eager"
    store(base, EAGER if fault == "eager_job" else GRAPH, data, **detail)
    path = tmp_path / "invalid.zip"
    with pytest.raises(ValueError):
        exporter.pack(base, path)
    assert not path.exists()


@pytest.mark.parametrize("fault", ["removed_both", "forged_eager", "changed_status", "changed_summary",
                                   "removed_job", "raw_hash"])
def test_archive_replay_checks_binding_after_checksums_are_rebuilt(tmp_path, exporter, fault):
    base = tmp_path / "results"
    store(base, GRAPH, report(), mode="decode-graph", graph_only=True)
    original = tmp_path / "original.zip"
    exporter.pack(base, original)
    with ZipFile(original) as z:
        files = {name: json.loads(z.read(name)) for name in z.namelist() if name != "SHA256SUMS.json"}
    if fault in ("removed_both", "forged_eager"):
        del files[MEMBER]["graph_only"]
        del files["status.json"][GRAPH]["detail"]["graph_only"]
        if fault == "forged_eager":
            files[MEMBER]["eager_sha256"] = digest("missing sibling")
    elif fault == "changed_status":
        files["status.json"][GRAPH]["detail"]["graph_only"] = False
    elif fault == "changed_summary":
        files[MEMBER]["eager_sha256"] = digest("eager")
    elif fault == "removed_job":
        del files[MEMBER]
    elif fault == "raw_hash":
        files["index.json"]["raw"][MEMBER] = digest("changed")
    path = tmp_path / "rebuilt.zip"
    encoded = {name: exporter.encode(value) for name, value in files.items()}
    encoded["plan.json"] = (tmp_path / "plan.json").read_bytes()
    with ZipFile(path, "x") as z:
        for name, payload in encoded.items():
            z.writestr(name, payload)
        z.writestr("SHA256SUMS.json", exporter.encode({k: exporter.hashed(v) for k, v in encoded.items()}))
    path.with_suffix(".zip.sha256").write_text(sha(path) + "  " + path.name)
    with pytest.raises(ValueError, match="native|Native|graph-only"):
        exporter.verify(path)
