"""The offline admission experiments never grant a hardware pass."""
from dataclasses import replace
from hashlib import sha256
import json
import os

import pytest

from cdna2.io import digest, read, save
from scripts.mi210 import admission_audit as audit, startup_audit, weight_recheck as weights


@pytest.mark.parametrize("workers", (1, 2, 4, 8))
def test_full_block_coverage_including_short_tail(tmp_path, workers):
    path = tmp_path / "shard"
    data = bytes(range(103))
    path.write_bytes(data)
    original = path.stat()
    ref = weights.index(path, len(data), sha256(data).hexdigest(), block=16)
    weights.recheck(path, ref, workers)
    for offset in (0, 15, 16, 49, 95, 96, 102):
        path.write_bytes(data[:offset] + b"X" + data[offset+1:])
        os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))
        with pytest.raises(ValueError, match="Changed block"):
            weights.recheck(path, ref, workers)
    path.write_bytes(data)
    for bad in (replace(ref, hashes=ref.hashes[::-1]), replace(ref, hashes=ref.hashes[:-1]),
                replace(ref, block=0)):
        with pytest.raises(ValueError):
            weights.recheck(path, bad, workers)
    for bad in (data[:-1], data + b"extra"):
        path.write_bytes(bad)
        with pytest.raises(ValueError):
            weights.recheck(path, ref, workers)


def test_recheck_rejects_wrong_reference_and_midscan_change(tmp_path, monkeypatch):
    path = tmp_path / "shard"
    path.write_bytes(b"payload")
    with pytest.raises(ValueError, match="SHA-256"):
        weights.index(path, 7, "0"*64)
    ref = weights.index(path, 7, sha256(b"payload").hexdigest())
    for count in (True, 0, 17):
        with pytest.raises(ValueError):
            weights.recheck(path, ref, count)
    before = weights.identity(path)
    calls = iter([before, (*before[:-1], 0)])
    monkeypatch.setattr(weights, "identity", lambda _: next(calls))
    with pytest.raises(ValueError, match="changed shard"):
        weights.recheck(path, ref, 2)


def test_host_pilot_requires_index_both_orders_and_valid_timings(tmp_path, monkeypatch):
    path = tmp_path / "model"
    path.write_bytes(b"anonymous fixture")
    shard = dict(name=path.name, size=path.stat().st_size, sha256=sha256(path.read_bytes()).hexdigest())
    monkeypatch.setattr(weights, "locked_shard", lambda: shard)
    with pytest.raises(ValueError, match="index"):
        weights.benchmark(tmp_path, tmp_path / "wrong", pilot=True)
    ref = weights.index(path, shard["size"], shard["sha256"])
    monkeypatch.setattr(weights, "INDEX_SHA", digest(vars(ref)))
    weights.benchmark(tmp_path, tmp_path / "pilot", pilot=True)
    data = read(tmp_path / "pilot/summary.json")
    assert weights.pilot_summary(data)["abba_s"] == [s["seconds"] for s in data["samples"]]
    for bad in (dict(samples=data["samples"][:-1]), dict(checksum="0" * 64), dict(index_sha256="a" * 64),
                dict(index_seconds=False), dict(median_s={}), dict(samples=data["samples"][1:] + data["samples"][:1])):
        with pytest.raises(ValueError):
            weights.pilot_summary({**data, **bad})


def test_supervised_startup_does_not_accept_unfinished_or_unrelated_queues(tmp_path):
    status = {k: dict(state="pass") for k in ["loop-down", *map(str, range(26))]}
    status["startup-audit"] = dict(state="running")
    for bad in ({"loop-down": dict(state="running")}, {"startup-audit": dict(state="pass")},
                {"unexpected": dict(state="pass")}):
        save(tmp_path / "status.json", {**status, **bad})
        with pytest.raises(ValueError, match="prefix"):
            startup_audit.supervised(tmp_path)


def test_fixed_stream_times_do_not_include_gaps_or_failed_requests():
    row = dict(status="pass", done=True, engine=1, block=0, input_tokens=1024, output_tokens=128,
               start=1, first=2, end=5)
    other = dict(row, block=1, start=50, first=60, end=70)
    assert audit.streams([row, other], range(2), 1) == 24
    for bad in ([], [row], [other, row], [row, dict(other, start=4)], [row, dict(other, status="failed")]):
        with pytest.raises(ValueError):
            audit.streams(bad, range(2), 1)


def test_instrumented_servers_and_conditional_trials_count_separately():
    assert audit.counts(dict(name="reasoning")) == (1, 0)
    assert audit.counts(dict(name="model-eager")) == (2, 1)
    assert audit.counts(dict(name="expert-dspark-c2", expert_decode=dict(order=list(range(4))))) == (4, 4)
    assert audit.counts(dict(name="loop-down", argv=[])) == (0, 0)
    assert audit.counts(dict(name="trace-graph", argv=["cdna2.layer_probe"])) == (1, 1)


def test_private_readiness_report_requires_closed_passes_and_excludes_raw_data(tmp_path):
    state = dict(state="pass", code=0, start=100, end=300)
    save(tmp_path / "status.json", {
        "reasoning": state, "model-eager": state, "trace-graph": dict(state, state="failed"),
        "expert-dspark-c1": dict(state, detail=dict(requests=0)),
        "expert-dspark-c2": dict(state, detail=dict(requests=72)),
        "profile-dspark": state,
    })
    with pytest.raises(ValueError, match="closed"):
        startup_audit.summarize(tmp_path)
    (tmp_path / "complete").touch()
    results = tmp_path / "results"
    save(results / "mini-tp1-cache0-reasoning/startup.json", dict(seconds=20))
    for i in (0, 1):
        d = results / f"mini-tp1-cache{i}-private-name"
        save(d / "dispatch.json", dict(mode_requested="eager", prefix_cache=bool(i)))
        save(d / "startup.json", dict(seconds=10+i, extra="discard"))
        for arm in ("control", "expert"):
            d = tmp_path / "decode/expert-dspark-c2" / f"{arm}-{i}" / f"dspark-{i}"
            save(d / "startup.json", dict(seconds=25))
    profile = results / "profile-dspark/engine/startup.json"
    save(profile, dict(seconds=8))
    report = startup_audit.summarize(tmp_path)
    assert report["starts"] == 8 and report["startup_s"] == 149
    assert report["jobs"]["expert-dspark-c1"]["starts"] == 0
    assert "trace-graph" not in report["jobs"]
    assert all(s not in json.dumps(report) for s in ("private-name", "discard"))
    for seconds in (False, -1, 300):
        save(profile, dict(seconds=seconds))
        with pytest.raises(ValueError):
            startup_audit.summarize(tmp_path)
