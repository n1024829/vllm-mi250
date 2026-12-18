from collections import Counter

import pytest

from cdna2.io import digest, save, save_rows, sha
from cdna2.models import ROOT
from scripts import mini_load_sites as sites
from scripts.mi210 import chunk_report as report, chunk_sites, review_compact as review, sampler_repeat as sampler
from scripts.prefill_four import extend, reference


@pytest.mark.parametrize("arm", list(chunk_sites.ARMS))
def test_launch_receipt(parity, arm):
    from test_mini_prefill import dispatch
    core = {"mini_kv_dspark.py": (ROOT/"cdna2/mini_kv_dspark.py").read_text(encoding="utf8")}
    packed = sites.mini_dspark_stage.adapt(parity, core, "bf16")
    def load(key):
        return packed[key] if key in packed else parity[key.split("/", 1)[1]]
    changed = sites.prefill(load)
    moe = changed[chunk_sites.MOE].replace("x.shape[0] in (256, 512)", f"x.shape[0] in {chunk_sites.ARMS[arm]!r}")
    op = changed[sites.OPS]
    compile(extend(op), "four", "exec")
    source = {"moe.py": moe, "ops/cdna2.py": chunk_sites.projections(op)}
    for n in (1, 32, 255, 256, 257, 511, 512, 513, 4096):
        for kind in (("solo", "mixed", "graph", "unsupported", "padded-last") if n in (256, 512) else ("solo",)):
            counts = Counter()
            for nv, visits in ((True, 44), (False, 4)):
                for loop in range(3):
                    receipt = []
                    calls = dispatch(source, n, nv, kind, loop, receipt=receipt)
                    assert calls.count("_quantize_rows") == 2
                    assert [r[1] for r in receipt if r[1]] == [8, 1]
                    if loop == 0:
                        counts.update(tuple(r) for r in receipt for _ in range(visits))
            assert counts == report.expected(arm if kind == "solo" else "control", n)


def test_four_residuals():
    assert reference([0]*7+[1]*3+[2]+[-1]*2) == [4, 0, 0, 0, 2, 0, 1, 2, 0, 1, 1, 0, 0]
    assert reference([0]*8+[1]*3+[-1], 3) == [3, 0, 0, 3, 0, 0, 2, 0, 3, 0, 0, 0]


def test_compact_corruption_and_sensitivity(tmp_path):
    path = tmp_path/"a.checked.json"
    save(path, [1])
    path.with_suffix(".sha256").write_text(sha(path))
    assert review.checked(path) == [1]
    save(path, [2])
    with pytest.raises(ValueError):
        review.checked(path)
    r = dict(ttft=2., server=1., decode=3., client_tps=5., server_tps=10.)
    assert review.stats([r]*3, 10)["client_tps"] == 5.
    assert review.paired([r]*3, [r, r, dict(r, ttft=4)])["ttft"]["leave_one_out"] == [1, 1.5]
    with pytest.raises(ValueError):
        review.stats([r], 11)


def event(name, ts, cat="kernel"):
    return dict(name=name, ts=ts, dur=2, cat=cat, ph="X", args=dict(stream=1))


def test_trace_and_dispatch(tmp_path):
    calls = list(report.expected("only256", 256).elements())
    data = dict(phase="x", pos=0, length=256, width=256, start=1, end=2, captured=True, calls=calls)
    save_rows(tmp_path/"chunks.jsonl", [data])
    events = [event(c[3], i*3) for i, c in enumerate(calls)]
    events += [event("attention", 1), event("gemm", 3), event("torch", 0, "cpu_op")]
    save(tmp_path/"chunk-x-0.json", dict(traceEvents=events))
    row, = report.chunks(tmp_path, "x", "only256", 256, "profile")
    assert row["profile"]["gpu"]["overlap_us"] == 3
    assert row["profile"]["summed_us"]["planner"] == 8
    for bad in (events[1:], events[:-1], events[:-2], events+[event("_packed_mm", 999)]):
        with pytest.raises(ValueError):
            report.profile(bad, calls)
    with pytest.raises(ValueError):
        report.chunks(tmp_path, "x", "only512", 256, "profile")
    with pytest.raises(ValueError):
        report.chunks(tmp_path, "x", "only256", 256, "timing")


def test_readers(tmp_path):
    queued, admitted, batches = [], [], []
    for i, (s, n) in enumerate(((121705, 1), (121705, 4), (121706, 1), (121706, 4))):
        clocks, reqs = [], []
        for _ in range(n):
            key = str(len(queued))
            queued.append(dict(prompt=key, queued=2))
            admitted.append(dict(prompt=key, admitted=3))
            clocks.append(dict(prompt=key, start=1, first=4, last=9, end=10, hits=262144, tokens=256))
            reqs.append(dict(prompt=key, ttft=3, decode_tps=51))
        path = tmp_path/f"{i}-clock.json"
        save(path, clocks)
        batches.append(dict(phase=str(i), clients=n, seed=s, requests=reqs))
    save_rows(tmp_path/"queue.jsonl", queued)
    save_rows(tmp_path/"admit.jsonl", admitted)
    assert [x["queue_s"] for x in report.readers(tmp_path, batches)] == [1]*10
    clocks[0]["hits"] = 245760
    save(path, clocks)
    with pytest.raises(ValueError):
        report.readers(tmp_path, batches)


def test_sampler_repeat(monkeypatch):
    cases = {name: dict(input_ids=[i], max_tokens=64) for i, name in enumerate(sum(sampler.bench.GROUPS, ()))}
    monkeypatch.setattr(sampler.bench.dspark_pair, "CASES_SHA", digest(cases))
    records, reviews = [], {}
    for seed, arm in sampler.JOBS:
        batches = []
        for mode, group, items in sampler.matrix(cases):
            n = len(items)
            requests = []
            for item in items:
                key = digest(item["input_ids"])
                if mode == "natural":
                    reviews[seed, arm, n, key] = "correct"
                requests.append(dict(prompt=key, tokens=32, finish="length" if mode == "fixed" else "stop",
                                     elapsed=2, ttft=1, decode_tps=31))
            batches.append(dict(mode=mode, group=group, clients=n, requests=requests, seed=seed,
                                target_widths=[8*n], draft_widths=[8*n], steps=10, accepted=[1]*7,
                                expected_hits=None, overlap=.5, emitted=3, aggregate_tps=100+10*(arm!="greedy")))
        records.append(dict(site="matched", seed=seed, arm=arm, peak=1, graphs={"8": 2}, batches=batches))
    assert sampler.evaluate(records, cases, reviews)["eligible_for_review"]
    records[1]["batches"][-1]["requests"][0].update(tokens=64, finish="length")
    key = records[1]["batches"][-1]["requests"][0]["prompt"]
    reviews[181211, "probabilistic", 4, key] = "cap"
    assert not sampler.evaluate(records, cases, reviews)["eligible_for_review"]
    with pytest.raises(ValueError):
        sampler.evaluate(records[:-1], cases, reviews)


@pytest.mark.parametrize("fault", ["output", "prompt", "dispatch", "profile"])
def test_compare_rejects_drift(fault):
    starts = {}
    for arm in chunk_sites.ARMS:
        samples = []
        for i, length in report.matrix(0):
            chunks = []
            for pos in range(0, length, 512):
                width = min(length-pos, 512)
                counts = {f"{k}/{rep}/{int(nv)}": count for (_, rep, nv, k), count in report.expected(arm, width).items()}
                chunks.append(dict(pos=pos, width=width, dispatch=counts))
            samples.append(dict(spec=(i, length), chunks=chunks, ttft=1, decode=2, server=.9,
                                proof=dict(prompt=str(i), output="same", tokens=32, finish="length")))
        starts[arm] = dict(arm=arm, order=0, profile=False, plan="p", peak_hbm_bytes=1, samples=samples)
    assert report.compare(starts)["both/768/ttft"] == 1
    assert report.effects(starts)["effects_s"]["768/ttft"]["interaction"] == 0
    row = starts["both"]["samples"][0]
    if fault == "dispatch":
        row["chunks"][0]["dispatch"].clear()
    elif fault == "profile":
        starts["both"]["profile"] = True
    else:
        row["proof"][fault] = "changed"
    with pytest.raises(ValueError):
        report.compare(starts)
