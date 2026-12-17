"""Exercise complete synthetic launch histories without starting a server."""

import hashlib
import json
import zipfile

import pytest

from cdna2.io import canonical, digest, sha
from scripts import cpu_scheduler as sched
from scripts.mi210 import prefill_scan as scan


def test_plan_is_data_only(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected execution")

    for function in ("serving", "call", "stream_request"):
        monkeypatch.setattr(sched.serve, function, forbidden)
    data = sched.plan("a"*64)
    assert data == sched.plan("a"*64)
    assert not data["execution_authorized"] and data["clients"] == 1 and "argv" not in canonical(data)
    assert [r["name"] for r in data["launches"]] == ["budget512", "budget4096", "budget2048", "budget8192"]
    for row, b in zip(data["launches"], sched.REPEAT):
        assert row["fresh_server"] and row["effective"] == dict(
            mode="decode-graph", method="none", tp=1, world_size=1, kv="bfloat16", max_num_batched_tokens=b,
            max_num_seqs=1, max_model_len=8320, prefix_cache=False)
    assert [(r["block"], r["prompt_tokens"]) for r in data["requests_per_launch"]] == list(scan.schedule(False))
    assert sum(r["phase"] == "measured" and r["generated"] == 32 for r in data["requests_per_launch"]) == 6
    with pytest.raises(ValueError):
        sched.plan("?")


def synthetic(tmp_path, phase, *, leader=4096, tie=False, fault=None):
    order = scan.BUDGETS if phase == "history" else sched.REPEAT
    names = [f"budget{b}" for b in order]
    audit = dict(expected=names, jobs={}, states={"pass": len(names)})
    launches, members, samples, status = [], {}, [], {}
    for i, (name, budget) in enumerate(zip(names, order)):
        spec = sched.profile(budget)
        latency = 2 if budget == leader or (tie and budget == 8192) else 4
        latency += .01 if phase == "repeat" else 0
        checks = []
        for block, n in scan.schedule(False):
            ttft = 9 if block == -1 else latency + block*.001
            checks.append(dict(phase="warmup" if block < 0 else "measured", block=block, prompt_tokens=n,
                               prompt_sha256=digest(n), generated=32, generated_sha256=digest([n]),
                               elapsed=ttft + 1, tpot_s=.02, ttft_s=ttft, token_events=32))
        report = dict(diagnostic=True, build_sha256="a"*64, chunk_budget=budget, length=8320, checks=checks,
                      prefix_cache=False, request_sha256=spec["request_sha256"], graph_replay_verified=True,
                      full_graph_counts={"1": 187})
        start = 100 + i*60
        peak = 1024 + budget
        status[name] = dict(start=start, end=start+60, state="pass", code=0)
        audit["jobs"][name] = dict(duration_s=60, peak_sampled_bytes=peak, state="pass", code=0)
        for offset in range(60):
            if fault == "gap" and not i and offset in (2, 3):
                continue
            samples.append(dict(job=name, time=start + offset, hbm_devices=[dict(used_bytes=peak)]))
        audit[name] = report
        launches.append(dict(receipt_sha256=digest(report), starts=digest([phase, i]), effective=spec["effective"]))
        prefix = f"server-{len(names)-1-i}/"  # Redacted directories can be sorted by name.
        worker = dict(method="none", rank=1 if fault == "worker" else 0)
        members[prefix + "worker-0.json"] = worker
        members[prefix + "dispatch.json"] = dict(method="none", prefix_cache=False, workers=[worker])
        members[prefix + "receipt.json"] = report
    audit["health"] = dict(count=len(samples), peak_sampled_bytes=max(j["peak_sampled_bytes"]
                                                                    for j in audit["jobs"].values()))
    if fault == "status":
        status[names[1]]["start"] -= 1
        status[names[1]]["end"] -= 1
    if fault == "peak":
        samples[0]["hbm_devices"][0]["used_bytes"] *= 2
    members["status.json"] = status
    raw = {k: canonical(v).encode() for k, v in members.items()}
    raw["telemetry.jsonl"] = "\n".join(map(canonical, samples)).encode()
    hashes = {k: hashlib.sha256(v).hexdigest() for k, v in raw.items()}
    if fault == "member":
        hashes["status.json"] = "0"*64
    path = tmp_path / f"{phase}.zip"
    with zipfile.ZipFile(path, "w") as z:
        for k, v in raw.items():
            z.writestr(k, v)
        z.writestr("SHA256SUMS.json", canonical(hashes))
    path.with_suffix(".zip.sha256").write_text(f"{sha(path)}  {path.name}\n")
    audit["archives"] = {"final": dict(members=len(hashes), bytes=path.stat().st_size, sha256=sha(path))}
    return {phase: audit, phase + "_export": path, phase + "_launches": launches}


def pair(tmp_path, **kwargs):
    return {**synthetic(tmp_path, "history"), **synthetic(tmp_path, "repeat", **kwargs)}


def test_complete_synthetic_reversed_scan(tmp_path):
    result = sched.compare(**pair(tmp_path))
    assert result["status"] == "consistent_ttft_lead" and result["latency_leader"] == 4096
    assert not result["adoption_authorized"]
    assert len(result["history"]["rows"]) == 10 and len(result["repeat"]["rows"]) == 8
    row = result["repeat"]["rows"][3]
    assert row["prompt_tokens"] == 8192 and row["chunk_budget"] == 4096
    assert row["measured"] == 3 and row["warmups"] == 1
    assert row["ttft_s"] == pytest.approx(2.011) and row["elapsed"] == pytest.approx(3.011)
    assert row["decode_tps"] == 50 and row["peak_sampled_bytes"] == 5120
    assert row["vs_512"]["ttft_saved_ms"] == pytest.approx(2000)
    assert row["vs_4096"]["ttft_saved_ms"] == 0
    assert result["history"]["coverage"]["budget512"]["samples"] == 60


@pytest.mark.parametrize("kwargs", [dict(tie=True), dict(leader=8192)])
def test_inconclusive(tmp_path, kwargs):
    result = sched.compare(**pair(tmp_path, **kwargs))
    assert result["status"] == "inconclusive" and result["latency_leader"] is None


@pytest.mark.parametrize("field", ["repeat", "history_export", "repeat_export", "history_launches", "repeat_launches"])
def test_incomplete(tmp_path, field):
    evidence = pair(tmp_path)
    evidence.pop(field)
    result = sched.compare(**evidence)
    assert result["status"] == "incomplete" and result["latency_leader"] is None


@pytest.mark.parametrize("fault", ["gap", "worker", "peak", "member", "status"])
def test_archive(tmp_path, fault):
    result = sched.compare(**pair(tmp_path, fault=fault))
    assert result["status"] == "invalid" and result["latency_leader"] is None


@pytest.mark.parametrize("fault", ["duplicate", "order", "no_control", "partial", "peak", "warmup", "prompt",
                                   "skipped", "replay", "mixed_16k", "timing", "too_short", "changed_build", "measured",
                                   "stale_rates", "reused", "reused_history", "profile", "unbound", "sidecar"])
def test_invalid_evidence(tmp_path, fault):
    evidence = pair(tmp_path)
    audit, obs = evidence["repeat"], evidence["repeat_launches"]
    r = audit["budget8192"]
    if fault == "duplicate":
        audit["expected"].append("budget512")
    elif fault == "order":
        audit["expected"].reverse()
    elif fault == "no_control":
        del audit["budget512"]
    elif fault == "partial":
        del audit["budget2048"]
    elif fault == "peak":
        del audit["jobs"]["budget4096"]["peak_sampled_bytes"]
    elif fault == "warmup":
        r["checks"][0]["generated_sha256"] = digest("changed")
    elif fault == "prompt":
        r["checks"][1]["prompt_sha256"] = digest("changed")
    elif fault == "skipped":
        r["graph_replay_verified"] = False
    elif fault == "replay":
        r["full_graph_counts"]["1"] = 1
    elif fault == "mixed_16k":
        r["length"] = 16512
    elif fault == "timing":
        r["checks"][1]["elapsed"] = r["checks"][1]["ttft_s"] + .01
    elif fault == "too_short":
        audit["jobs"]["budget4096"]["duration_s"] = 1
    elif fault == "changed_build":
        r["build_sha256"] = "b"*64
    elif fault == "measured":
        r["checks"].pop()
    elif fault == "stale_rates":
        audit["rates"] = []
    elif fault == "reused":
        obs[1]["starts"] = obs[0]["starts"]
    elif fault == "reused_history":
        obs[0]["starts"] = evidence["history_launches"][0]["starts"]
    elif fault == "profile":
        obs[0]["effective"]["max_num_batched_tokens"] = 4096
    elif fault == "unbound":
        obs[1]["receipt_sha256"] = obs[2]["receipt_sha256"]
    elif fault == "sidecar":
        evidence["repeat_export"].with_suffix(".zip.sha256").write_text("bad")
    result = sched.compare(**evidence)
    assert result["status"] == "invalid" and result["latency_leader"] is None


@pytest.mark.parametrize("field", ["build_sha256", "prompt_sha256", "generated_sha256"])
def test_between_scan_mismatch_even_with_consistent_launches(tmp_path, field):
    evidence = pair(tmp_path)
    audit = evidence["repeat"]
    for key in audit["expected"]:
        if field == "build_sha256":
            audit[key][field] = "b"*64
        else:
            for row in audit[key]["checks"]:
                row[field] = digest([row["prompt_tokens"], "other"])
    result = sched.compare(evidence["history"], audit)
    assert result["status"] == "invalid" and "across sweeps" in result["reason"]
