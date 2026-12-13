"""Offline DSpark diagnostics must never turn partial evidence into measurements."""

import json
import runpy
import sys
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import pytest

from cdna2 import serve, spec_bench
from cdna2.io import read, save, sha
from cdna2.mini_frames import END, EOS, MODEL, TEXT
from scripts import dspark_cost as cost, dspark_device as device, dspark_fake as fake
from scripts import dspark_pair as pair, dspark_summary as summary, dspark_workloads as workloads

ROOT = Path(__file__).parents[3]


def test_manifest():
    records = read(ROOT / "configs/dspark-workloads.json")
    study = [r for r in records if not r.get("held_out")]
    assert len(study) == 10 and len({r["prompt"] for r in records}) == len(records)
    assert {r["category"] for r in study[:5]} == {r["category"] for r in study[5:]}
    assert {r["category"] for r in study[:5]} == {"maths", "reasoning", "prose", "tool", "code"}
    assert len(records) > len(study)
    for r in records:
        req = workloads.request(r)
        assert req["temperature"] == 0 and req["messages"][-1]["content"] == r["prompt"]
        if r["category"] == "tool":
            assert req["tool_choice"] == "auto" and req["parallel_tool_calls"] is False


@pytest.mark.parametrize("fault", fake.FAULTS)
def test_bad_evidence_never_publishes_pairs(tmp_path, fault):
    expected = "Insufficient verification counters" if fault == "steps" else None
    with pytest.raises((ValueError, KeyError, FileNotFoundError), match=expected):
        fake.rehearse(tmp_path, fake.synthetic(), n=2, fault=fault)
    assert (tmp_path / "eager/result.json").exists()
    assert not (tmp_path / "decode-graph/result.json").exists()


def test_reconstruct_and_tamper(tmp_path):
    fake.rehearse(tmp_path, fake.synthetic())
    graph = tmp_path / "decode-graph"
    report = pair.verify(graph)
    samples = report["pairs"]
    assert len(samples) == 8 and samples[0]["counters"]["accepted"] == 0
    assert {r["frames"][0]["calls"] for r in samples} == {0, 1}
    assert {r["frames"][0]["finish"] for r in samples} == {"stop"}
    assert len({r["generated"] for r in samples}) > 1
    with pytest.raises(ValueError, match="Synthetic"):
        cost.calculate("measured", graph)
    path = tmp_path / "eager/dspark-1/dispatch.json"
    save(path, dict(read(path), prefix_cache=True))
    with pytest.raises(ValueError):
        pair.verify(graph)


@pytest.mark.parametrize("size", [4, 16])
def test_graph_sizes(tmp_path, size):
    cfg = fake.plan(tmp_path, "decode-graph", fake.synthetic(), size)
    with pytest.raises(ValueError, match="capture"):
        pair.cohorts(cfg)


def test_zero_is_not_a_missing_counter_or_a_qualification():
    a = dict(prefill_count=0, prefill_sum=0, decode_count=0, decode_sum=0, steps=0,
             accepted=0, verified=0, proposed=0, **{f"pos{i}": 0 for i in range(7)})
    b = dict(a, prefill_count=1, prefill_sum=1, decode_count=1, decode_sum=1, steps=4,
             verified=28, proposed=28)
    assert pair.delta(a, b, 1, True)["accepted"] == 0
    with pytest.raises(ValueError):
        spec_bench.delta(a, b, 1, True)
    with pytest.raises(ValueError):
        pair.delta(a, dict(b, pos3=1), 1, True)
    with pytest.raises(ValueError):
        pair.delta(a, dict(b, steps=0), 1, True)
    for row in (a, b):
        del row["pos0"]
    with pytest.raises((ValueError, KeyError)):
        pair.delta(a, b, 1, True)


def test_known_zero_proposals_are_never_live_draft_evidence():
    chunk = dict(pair.marker("start", "recovery"), requested_steps=0, execution=None, scheduled=[512],
                 num_reqs=1, width=512, padded=512, is_prefilling=[True], has_prefill=True,
                 draft_tokens=0, decode_graph_eligible=False, seq=1)
    assert pair.kind_of(chunk, "decode-graph") == "context"
    final = dict(chunk, scheduled=[8], width=8, padded=8, is_prefilling=[False], has_prefill=False,
                 draft_tokens=7, decode_graph_eligible=True)
    assert pair.kind_of(final, "decode-graph") == "terminal"
    for invalid in (dict(final, requested_steps=None), dict(final, requested_steps=7),
                    dict(final, execution="eager"), dict(final, requested_steps=7, execution="eager"),
                    dict(final, requested_steps=3), dict(chunk, decode_graph_eligible=True)):
        with pytest.raises(ValueError):
            pair.kind_of(invalid, "decode-graph")
    with pytest.raises(ValueError):
        spec_bench.draft_evidence.classify(chunk, "eager", 8)


def test_stream_contract():
    item = fake.synthetic()["a"]
    generated = [MODEL, TEXT, 14, END, EOS]
    data = [
        dict(choices=[dict(index=0, prompt_token_ids=item["input_ids"], token_ids=generated[:1])]),
        dict(choices=[dict(index=0, token_ids=generated[1:], finish_reason="stop")]),
        dict(choices=[], usage=dict(prompt_tokens=3, completion_tokens=5)),
    ]
    lines = [b"data: "+json.dumps(d).encode() for d in data]
    with patch.object(device.time, "perf_counter", side_effect=[1, 2, 3]):
        record = device.parse(lines+[b"data: [DONE]"], 0)
    assert pair.stream(item, record)["state"] == "ended"
    for broken in (lines, lines[:1]+lines, lines[:2]+lines[1:], lines[:2]+[b"data: [DONE]"]):
        with pytest.raises(ValueError):
            device.parse(broken, 0)
    assert pair.frame(item, [MODEL, TEXT]+[12]*14, "length")["state"] == "text"
    for finish in ("length", "stop"):
        with pytest.raises(ValueError):
            pair.frame(item, [MODEL, TEXT, 12], finish)


def test_no_live_dry_run(capsys):
    with (patch.object(sys, "argv", ["probe", "--probe"]),
          patch.object(serve, "serving", side_effect=AssertionError),
          patch("socket.socket", side_effect=AssertionError),
          patch("subprocess.Popen", side_effect=AssertionError)):
        device.main()
    assert json.loads(capsys.readouterr().out)["execute"] is False


def test_original_smoke_rechecks_raw_evidence(tmp_path):
    simulate = runpy.run_path(str(ROOT / "scripts/dspark-rehearse.py"))["fake"]
    out = tmp_path / "smoke"
    simulate(out, "eager", method="dspark", smoke=True)
    report = read(out / "result.json")
    device.verify_smoke(out, report)
    with pytest.raises(ValueError, match="controls"):
        device.verify_smoke(out, dict(report, paired_decode_speedup=1.0))
    counters = out / "dspark-0/counters.json"
    save(counters, dict(read(counters), accepted=0))
    with pytest.raises(ValueError, match="counters"):
        device.verify_smoke(out, report)


def test_cache_probe_keeps_public_command_closed(tmp_path):
    cfg = pair.trial(fake.plan(tmp_path, "eager", fake.synthetic(), 1), "dspark")
    with pytest.raises(ValueError):
        serve.serve_command(dict(cfg, prefix_cache=True))
    assert "--no-enable-prefix-caching" in serve.serve_command(cfg)
    cmd = device.probe_command(dict(cfg, api_validation=True))
    assert "--enable-prefix-caching" in cmd and cmd[-1] == "1024"
    a, b, c, again, reset = device.branches()
    assert a == again == reset and a[:1024] == b[:1024] and a[1024] != b[1024]
    assert a[:1031] == c[:1031] and a[1031] != c[1031]
    ids = [13]*32
    usage = dict(prompt_tokens=len(b), completion_tokens=32, prompt_tokens_details=dict(cached_tokens=1024))
    raw = dict(choices=[dict(prompt_token_ids=b, token_ids=ids, finish_reason="length")], usage=usage)
    assert device.check_branch(raw, b, 1024, ids) == ids
    for hits, control in ((0, ids), (1024, [14]*32)):
        with pytest.raises(ValueError):
            device.check_branch(raw, b, hits, control)


@pytest.mark.parametrize("fault", [None, "miss", "reset", "different", "no_calls"])
def test_isolated_probe(tmp_path, fault):
    driver = fake.Fake()
    root = tmp_path / "cache"
    plan = fake.plan(root, "eager", fake.synthetic(), 1)
    history = set()

    def api(path, data=None):
        enabled = driver.out.name == "dspark-1"
        if path.startswith("/server_info"):
            return dict(vllm_config=dict(
                cache_config=dict(enable_prefix_caching=enabled, prefix_cache_retention_interval=1024,
                                  cache_hit_alignment_tokens=64),
                model_config=dict(max_model_len=4096, enforce_eager=True),
                parallel_config=dict(world_size=1), scheduler_config=dict(max_num_batched_tokens=512)))
        if path == "/reset_prefix_cache":
            if fault != "reset":
                history.clear()
            return dict(success=True)
        assert path == "/v1/completions" and data["ignore_eos"]
        tokens = tuple(data["prompt"])
        hits = 0
        if enabled and history and fault != "miss":
            hits = 1088 if tokens in history else 1024
        if enabled:
            history.add(tokens)
        driver.requests += 1
        driver.steps += 31
        if fault != "no_calls":
            driver.proposal(1, 31)
        ids = [31 if fault == "different" and enabled else 37]*32
        return dict(choices=[dict(prompt_token_ids=list(tokens), token_ids=ids, finish_reason="length")],
                    usage=dict(prompt_tokens=len(tokens), completion_tokens=32,
                               prompt_tokens_details=dict(cached_tokens=hits)))

    original = serve.serve_command
    with (patch.object(serve, "call", side_effect=api), patch("socket.socket", side_effect=AssertionError),
          patch("subprocess.Popen", side_effect=AssertionError)):
        if fault:
            with pytest.raises(ValueError):
                device.cache_probe(root, plan, driver)
        else:
            device.cache_probe(root, plan, driver)
    assert serve.serve_command is original
    assert (root / "result.json").exists() == (fault is None)


@pytest.mark.parametrize("extra,saving,first,last", [
    (1, 1, 2, None), (3, 2, 3, None), (0, 1, 1, None), (0, 0, 1, None),
    (1, 0, None, None), (1, -1, None, None), (-5, -2, 1, 3), (0, -1, 1, 1),
])
def test_length(extra, saving, first, last):
    result = cost.crossover(Fraction(extra), Fraction(saving))
    assert (result["first"], result.get("last")) == (first, last)


def test_break_even():
    data = cost.calculate("hypothetical", ROOT / "configs/dspark-hypothetical.json")
    first, second = data["results"]
    assert first["crossover"]["first"] == 12
    assert first["linear_extra_total_s"] == pytest.approx(-0.01)
    assert first["block"]["required_accepted_per_step"] == 2
    assert first["block"]["finite_required_uniform_accepts"] == 5
    assert first["block"]["estimated_steps"] == 3 and first["block"]["unused_final_capacity"] == 3
    assert first["block"]["estimated_extra_total_s"] == pytest.approx(0.015)
    assert second["crossover"]["outcome"] == "never" and second["block"] is None
    assert second["peak_hbm_bytes"]["difference"] is None
    assert first["throughput_tps"]["dspark_over_none"] == pytest.approx(25.49/25)
    assert not cost.block_model(Fraction(1), Fraction(9), 7, 8)["feasible"]
    assert cost.block_model(Fraction(1), Fraction(8), 7, 8)["perfect_only"]
    assert cost.block_model(Fraction(1), Fraction(1), 0, 8)["required_accepted_per_step"] == 0
    assert cost.block_model(Fraction(1), Fraction(1), 0, 0, 1)["finite_feasible"] is False
    for invalid in (float("nan"), float("inf"), -1, 0, False):
        with pytest.raises(ValueError):
            cost.positive(invalid)


def test_bound_summary_and_divergences(tmp_path):
    manifest = tmp_path / "manifest.json"
    save(manifest, [dict(name="fixture", category="code"), dict(name="absent", category="prose")])
    step = dict(prefix=1, anchor=1, accepted=0, draft=[99]*7, next_anchor=2,
                comparison=dict(reference=[99]*6+[11], match=False),
                rejection=dict(position=0, observed=99, expected=2))
    d = dict(generated=[1, 2], steps=[step], proposed=7, accepted=0, greedy=[1, 2], finish="step_limit")
    record = tmp_path / "study/fixture.json"
    save(record, dict(category="code", input_ids=[0], status="complete", decode=d,
                      manifest_sha256=sha(manifest), eos=EOS))
    save(tmp_path / "target/fixture.json", dict(input_ids=[0], comparison_sha256=sha(record), greedy=[1, 3],
                                               parity=False, committed=[1, 2]))
    r = summary.summarize(manifest, record.parent, tmp_path / "target")
    assert r["total"]["zero_steps"] == 1 and r["total"]["accepted_per_step"] == 0
    assert r["categories"]["code"]["first"]["draft"] == ["fixture", [0, 6]]
    assert r["categories"]["code"]["first"]["greedy"] == ["fixture", 1]
    assert r["categories"]["prose"]["coverage"] == {"missing": 1}
    save(record, dict(read(record), note="changed"))
    with pytest.raises(ValueError, match="Unbound"):
        summary.summarize(manifest, record.parent, tmp_path / "target")
