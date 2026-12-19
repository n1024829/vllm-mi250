"""Regression tests for the opt-in bundled DSpark decode study."""
import ast
import json

import pytest

from cdna2 import backend, stage
from cdna2.io import read, save, sha
from cdna2.models import ROOT
from scripts import mini100_dry, mini100_sites as sites, mini100_study as study


def test_isolated_sites(tmp_path):
    target = tmp_path/"cdna2_inkling"
    stage.assemble(target, 2, "lut-32x128+lut-32x64", read(ROOT/"scripts/mini-mi210-linear.json"),
                   3, mini_parity=True)
    (tmp_path/"cdna2").mkdir()
    (tmp_path/sites.TARGET).write_bytes((ROOT/sites.TARGET).read_bytes())
    packed = sites.mini_dspark_stage.adapt(backend.read_tree(target), {
        "mini_kv_dspark.py": (ROOT/"cdna2/mini_kv_dspark.py").read_text(encoding="utf8")}, "bf16")
    for name, content in packed.items():
        (tmp_path/name).write_text(content, encoding="utf8")
    arms = {arm: sites.changes(tmp_path, arm) for arm in sites.ARMS[1:]}
    assert arms["combined"] == arms["epilogue"] | arms["cache"] | arms["pick"]
    assert set(arms["epilogue"]) == {sites.OPS, sites.MOE, sites.TARGET}
    assert set(arms["cache"]) == {sites.DRAFT}
    assert set(arms["pick"]) == {sites.PICK}
    assert "_activated_w13" not in (tmp_path/sites.OPS).read_text()
    with pytest.raises(ValueError):
        sites.changes(tmp_path, "unknown")
    for name, content in arms["combined"].items():
        (tmp_path/name).write_bytes(content)
    assert mini100_dry.dispatch(tmp_path) == 10
    draft = ast.parse(arms["cache"][sites.DRAFT])
    methods = {node.name: ast.unparse(node) for node in ast.walk(draft)
               if isinstance(node, ast.FunctionDef) and node.name in ("context", "step", "attach_target")}
    assert methods["attach_target"].count("persistent=False") == 2
    assert "self._step_fp32" in methods["step"] and "self._context_fp32" in methods["context"]
    assert "weight.T.float()" not in methods["step"] + methods["context"]


def test_same_greedy_recipe(monkeypatch, tmp_path):
    monkeypatch.setattr(sites, "prepare", lambda _: {k: k for k in sites.ARMS})
    plan = study.plan(tmp_path)
    assert not plan["execution_authorized"]
    assert plan["draft"] == sites.dspark.draft_lock()
    for arm, cfg in plan["servers"].items():
        assert cfg["trial"] == arm and cfg["arm"] == "bf16"
        assert cfg["depth"] == 7 and cfg["sampler"] == "greedy" and cfg["sampling"]["temperature"] == 0
        spec = json.loads(cfg["argv"][cfg["argv"].index("--speculative-config")+1])
        assert spec["num_speculative_tokens"] == 7
        assert cfg["argv"] == plan["servers"]["bf16"]["argv"]


def test_pooled_rounds_exclude_first_and_close():
    metrics = dict(steps=5, output_tokens=17, requests=2)
    rows = [dict(start=0, first=1, last=1.125, end=2), dict(start=3, first=5, last=5.125, end=6)]
    study.round_metrics(metrics, rows)
    assert metrics["pooled_ms_per_step"] == 50
    assert metrics["pooled_decode_tps"] == 60
    with pytest.raises(ValueError):
        study.round_metrics(metrics, rows[:1])
    with pytest.raises(ValueError):
        study.round_metrics(dict(metrics, steps=0), rows)


@pytest.fixture
def profiles(monkeypatch):
    monkeypatch.setattr(sites, "prepare", lambda _: {k: k for k in sites.ARMS})
    record = study.plan(None)
    assert [job["arm"] for job in record["schedule"]["profiles"]] == [
        "bf16", "epilogue", "cache", "pick", "combined"]
    rows = [dict(job, site=job["arm"], manifest="test", marks=study.marks(job["arm"]),
                 status="complete", synthetic=False, sampled=False, grouped=False,
                 work={"1": "solo", "4": "concurrent"}, peak_hbm_bytes=1,
                 target_graphs={"8": 1, "32": 1},
                 profiles={"1": dict(graph_launches=1, busy_us=c1), "4": dict(graph_launches=1, busy_us=c4)})
            for job, c1, c4 in zip(record["schedule"]["profiles"], [1, 9, 8, 8, 2], [1, 3, 4, 5, 2])]
    return record, rows


def test_two_fresh_comparisons(profiles):
    record, rows = profiles
    decision = study.select_finalists(record, "test", rows)
    assert decision["finalists"] == ["cache", "combined"]
    assert len(rows) + sum(map(len, decision["timings"])) == 13
    for arm, jobs in zip(decision["finalists"], decision["timings"], strict=True):
        assert [j["arm"] for j in jobs] == ["bf16", arm, arm, "bf16"]
        assert [j["order"] for j in jobs] == [0, 0, 1, 1]
        assert not any(j["profile"] for j in jobs)
    rows[1]["profiles"]["1"]["busy_us"] = 7
    assert study.select_finalists(record, "test", rows)["finalists"] == ["epilogue", "combined"]


@pytest.mark.parametrize("change", [
    {"synthetic": True}, {"profile": False}, {"status": "failed"}, {"manifest": "other"},
    {"site": "wrong"}, {"work": {"1": "different", "4": "concurrent"}}, {"target_graphs": {"8": 1}},
])
def test_reject_bad_profile(profiles, change):
    record, rows = profiles
    rows[2].update(change)
    with pytest.raises(ValueError):
        study.select_finalists(record, "test", rows)


def test_profile_receipts(monkeypatch, tmp_path, profiles):
    record, rows = profiles
    monkeypatch.setattr(study, "verify", lambda manifest: record)
    paths = []
    for row in rows:
        path = tmp_path/row["arm"]
        path.mkdir()
        save(path/"summary.json", row)
        save(path/"receipt.json", dict(summary=sha(path/"summary.json"), pairs=None))
        paths.append(path)
    assert study.shortlist("test", paths)["finalists"] == ["cache", "combined"]
    for invalid in (paths[:-1], paths[::-1], [paths[0]]*5):
        with pytest.raises(ValueError):
            study.shortlist("test", invalid)
    save(paths[1]/"summary.json", {})
    with pytest.raises(ValueError, match="changed profile"):
        study.shortlist("test", paths)


def test_profile_work_excludes_timing():
    request = dict(prompt="a", output="b", tokens=64, finish="length", ttft=0.1)
    row = dict(spec={"clients": 1}, proof=dict(requests=[request]),
               metrics=dict(steps=9, accepted_by_position=[1]*7, output_tokens=64, verified=63))
    original = study.profile_work(row)
    request["ttft"] = 2
    assert study.profile_work(row) == original
    row["metrics"]["steps"] += 1
    assert study.profile_work(row) != original
    row["metrics"]["steps"] -= 1
    request["output"] = "c"
    assert study.profile_work(row) != original
