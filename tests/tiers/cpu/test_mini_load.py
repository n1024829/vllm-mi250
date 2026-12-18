"""CPU regressions for sealed-load scheduling, shape gates and result reductions."""
from copy import deepcopy
import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace as NS

import pytest

from cdna2 import backend, dspark_observe as obs, stage
from cdna2.io import read, rows, save_rows
from cdna2.models import ROOT
from scripts import dspark_device, mini_load as load, mini_load_sites as sites
from scripts.mini_load_device import deadline, LIMIT, profile_summary, reduce_phase
from scripts.mini_load_dry import fixture
from scripts.mini_load_report import compare, curve
from scripts.mini_study import RESERVE
from scripts.mini_study_driver import replay_counts


def test_refill_is_not_a_batch_barrier():
    admitted = Event()

    def request(item, i):
        if i == 0:
            assert admitted.wait(3), "Second slot stalled behind the first"
        if i == 2:
            admitted.set()
        return item

    result = load.pump([1, 2, 3, 4], 2, request)
    assert result == [1, 2, 3, 4]
    with pytest.raises(ArithmeticError):
        load.pump([1, 2], 1, lambda item, i: 1/i)


def test_work_conservation_and_drain():
    assert load.occupancy([6, 2, 2, 2], 2, "refill") == {2: 6}
    assert load.occupancy([6, 2, 2, 2], 2, "drain") == {2: 4, 1: 4}
    for n in load.LOADS:
        for mode in ("refill", "drain"):
            hist = load.occupancy([5, 8, 4, 9, 12], n, mode)
            assert sum(k*v for k, v in hist.items()) == 38


def test_grouped_control_waits_and_uses_global_seed_indices():
    done = set()

    def send(item, i):
        assert item == i
        assert set(range(i//4*4)) <= done
        done.add(i)
        return i+1

    assert load.pump(list(range(16)), 4, send, grouped=True) == list(range(1, 17))
    times = [dict(start=i//2*5, first=i//2*5+1, last=i//2*5+2, end=i//2*5+3,
                  completion_tokens=3, finish="length") for i in range(6)]
    assert "refill_tps" not in load.summarize(times, 2, grouped=True)
    with pytest.raises(ValueError, match="group drain"):
        load.summarize(times, 2)


def test_timeline_counts_stream_events(monkeypatch):
    clock = iter([1., 1.5, 2., 2.1])
    monkeypatch.setattr(dspark_device.time, "perf_counter", lambda: next(clock))
    chunks = [
        dict(choices=[dict(index=0, prompt_token_ids=[5], token_ids=[6])]),
        dict(choices=[dict(index=0, token_ids=[1, 2, 3])]),
        dict(choices=[dict(index=0, token_ids=[8, 7], finish_reason="length")]),
        dict(usage=dict(prompt_tokens=1, completion_tokens=6))]
    stream = [b"data: "+json.dumps(d).encode() for d in chunks]+[b"data: [DONE]"]
    row = dspark_device.parse(stream, .1, record_events=True)
    load.validate(dict(input_ids=[5], max_tokens=6), row, True)
    assert row["timeline"] == [(1., 1), (1.5, 3), (2., 2)]
    row["timeline"].pop()
    with pytest.raises(ValueError):
        load.validate(dict(input_ids=[5], max_tokens=6), row, True)


def inputs():
    return dict(history=[i % 1024 for i in range(16384)], turns=[[1100+i]*32 for i in range(16)])


def case(tmp_path, clients=4, depth=7):
    items = load.workloads(inputs(), "fixed", clients)
    for item in items:
        item["max_tokens"] = 64
    return fixture(tmp_path/"test", items, dict(kind="fixed", length=1024, seed=11, clients=clients), depth)


@pytest.mark.parametrize("n", load.LOADS)
@pytest.mark.parametrize("depth", [4, 7])
def test_refill_graph_widths(n, depth, tmp_path):
    args = case(tmp_path, n, depth)
    report = reduce_phase(*args)
    metrics = report["metrics"]
    assert metrics["output_tokens"] == 1024
    assert metrics["refill_tokens"] < metrics["output_tokens"]
    assert sum(metrics["inflight_fraction"]) == pytest.approx(1.)
    assert metrics["refill_tps"] == metrics["refill_tokens"]/metrics["refill_s"]
    assert str((depth+1)*n) in metrics["graphs"]
    with pytest.raises(ValueError, match="Missing target"):
        replay_counts("", [report["proof"]])


@pytest.mark.parametrize("fault", ["preemption", "owner", "replay", "stream", "cap", "counter", "padding",
                                   "overlap", "width", "return", "admission", "fallback"])
def test_reject_unproven_timing(tmp_path, fault):
    args = case(tmp_path)
    out, _, items, streams, before, after, spec, depth = args
    workers = rows(out/obs.WORKER)
    schedule = rows(out/obs.SCHEDULE)
    calls = rows(out/"draft-calls.jsonl")
    j = next(i for i, c in enumerate(calls) if not c["has_prefill"])
    if fault == "preemption":
        schedule[0]["preempted"] = True
    if fault == "owner":
        workers[j]["slots"][0]["owner_sha256"] = "other"
    if fault == "replay":
        workers[j]["replays"] = 0
    if fault == "stream":
        streams[3]["output_token_ids"][1] += 1
    if fault == "cap":
        streams[1]["finish"] = "stop"
    if fault == "counter":
        after["prefill_count"] -= 1
    if fault == "padding":
        calls[j]["padded"] += 8
    if fault == "overlap":
        for i, r in enumerate(streams):
            for key in ("start", "first", "last", "end"):
                r[key] += i*200
            r["timeline"] = [(t+i*200, n) for t, n in r["timeline"]]
    if fault == "width":
        calls[j]["query_width"] = 5
    if fault == "return":
        schedule.pop()
    if fault == "admission":
        schedule[0]["slots"][0]["computed"] = 32
    if fault == "fallback":
        workers[j]["execution"] = calls[j]["execution"] = "eager"
    for path, data in ((obs.WORKER, workers), (obs.SCHEDULE, schedule), ("draft-calls.jsonl", calls)):
        save_rows(out/path, data)
    with pytest.raises(ValueError):
        reduce_phase(*args)


def test_prefill_matrix_and_sites():
    for arm in sites.ARMS:
        cfg = sites.settings(Path("packed"), dict.fromkeys(sites.ARMS, "id"), arm)
        argv = cfg["argv"]
        spec = json.loads(argv[argv.index("--speculative-config")+1])
        assert spec["num_speculative_tokens"] == (4 if arm == "direct4" else 7)
        assert "--no-enable-prefix-caching" in argv
        assert cfg["length"] == (8704 if arm.startswith("prefill") else 4096)
    for n in load.LENGTHS:
        item, = load.workloads(inputs(), "prefill", 1, length=n)
        assert len(item["input_ids"]) == n and item["max_tokens"] == 32
    assert [r["clients"] for r in load.matrix("bf16", 1)[:6]] == [4, 4, 2, 2, 1, 1]
    assert len(load.matrix("prefill", 0)) == 15
    with pytest.raises(ValueError):
        load.matrix("wide", 0, profile=True)
    with pytest.raises(ValueError):
        load.workloads(inputs(), "fixed", 3)


def test_prefill_layout_guard():
    ns = {}
    exec(sites.prefill_stage.GUARD, ns)
    md = NS(max_query_len=512, num_actual_tokens=512, query_start_loc=NS(shape=(2,)), seq_lens=NS(shape=(1,)))
    ctx = NS(cudagraph_runtime_mode=NS(name="NONE"), attn_metadata={"layer": md})
    assert ns["_solo_prefill"](ctx, 512)
    md.query_start_loc.shape = (3,)
    assert not ns["_solo_prefill"](ctx, 512)
    md.query_start_loc.shape = (2,)
    ctx.cudagraph_runtime_mode.name = "FULL"
    assert not ns["_solo_prefill"](ctx, 512)


def test_deadline_and_trace():
    assert deadline(4+RESERVE+LIMIT, 4) == 4+LIMIT
    for end in (float("inf"), RESERVE+LIMIT-1):
        with pytest.raises(ValueError):
            deadline(end, 0)
    events = [dict(ph="X", name="hipGraphLaunch")]
    events += [dict(cat="kernel", ph="X", name=key, ts=t, dur=3) for t, key in
               [(10, "_packed_mm"), (11, "attention"), (17, "markov_step")]]
    summary = profile_summary(events)
    assert (summary["busy_us"], summary["overlap_us"], summary["gap_us"]) == (7, 2, 3)
    with pytest.raises(ValueError):
        profile_summary(events[1:])


def test_refuse_incompatible_pair(tmp_path):
    result = reduce_phase(*case(tmp_path))
    base = (dict(arm="bf16", manifest="abc", order=0, sampled=False, grouped=False, measurements=[result]),
            [result["proof"]["requests"]])
    candidate = deepcopy(base)
    candidate[0]["arm"] = "wide"
    assert compare(base, candidate)["ratios"]["fixed/4/1024"]["aggregate_tps"] == 1.
    grouped = deepcopy(base)
    grouped[0]["grouped"] = True
    assert "refill_tps" not in compare(grouped, base)["ratios"]["fixed/4/1024"]
    candidate[1][0][0]["output"] = "mismatch"
    with pytest.raises(ValueError, match="divergence"):
        compare(base, candidate)


def test_curve_isolates_seeds_and_caps():
    summary = dict(arm="bf16", sampled=False, grouped=False, measurements=[])
    pairs = []
    for spec in load.matrix("bf16", 0):
        n = spec["clients"]
        metrics = dict(completed=0, refill_decode_fraction=[0., .75], inflight_fraction=[0., .97],
                       aggregate_tps=20*n, refill_tps=25*n, ttft_s={}, elapsed_s={}, decode_tps={})
        summary["measurements"].append(dict(spec=spec, metrics=metrics))
        pairs.append([dict(prompt="p", output=str(spec["seed"]), tokens=32, finish="length")])
    report = curve((summary, pairs))
    assert report["fixed"]["4"][1]["refill_ratio"] == 4
    pairs[-1][0]["output"] = "changed"
    with pytest.raises(ValueError, match="Greedy stream"):
        curve((summary, pairs))


def test_wheel_geometry(tmp_path):
    target = tmp_path/"cdna2_inkling"
    stage.assemble(target, 2, "lut-32x128+lut-32x64", read(ROOT/"scripts/mini-mi210-linear.json"),
                   3, mini_parity=True)
    core = tmp_path/"cdna2"
    core.mkdir()
    for name in ("mini_kv_dspark.py", "dspark_config.py", "mini_width.py", "verifier_dispatch.py"):
        (core/name).write_bytes((ROOT/"cdna2"/name).read_bytes())
    packed = sites.mini_dspark_stage.adapt(backend.read_tree(target),
        {"mini_kv_dspark.py": (core/"mini_kv_dspark.py").read_text(encoding="utf8")}, "bf16")
    for name, code in packed.items():
        (tmp_path/name).write_text(code, encoding="utf8")
    for arm in sites.ARMS[1:]:
        changes = sites.changes(tmp_path, arm)
        for name, code in changes.items():
            compile(code, name, "exec")
        if arm == "wide":
            assert "if rows in (192, 256):" in changes[sites.OPS]
        if arm == "prefill":
            assert "_prefill_next" in changes[sites.OPS] and "_paired_mm" in changes[sites.OPS]
        if arm == "direct4":
            ns = dict(__package__="cdna2")
            exec(changes["cdna2/verifier_dispatch.py"], ns)
            for n in range(1, 5):
                md = NS(max_query_len=5, num_actual_tokens=5*n, query_start_loc=NS(shape=(n+1,)),
                        seq_lens=NS(shape=(n,)))
                ctx = NS(cudagraph_runtime_mode=NS(name="FULL"), attn_metadata={"attn": md})
                assert ns["eligible"](ctx, 5*n, (5, 10, 15, 20))
                md.is_prefill = True
                assert not ns["eligible"](ctx, 5*n, (5, 10, 15, 20))
