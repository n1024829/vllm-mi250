from contextlib import contextmanager
import json
from threading import Barrier

import pytest

from cdna2 import backend, bench, serve, stage
from cdna2.io import append, read, rows, save, save_rows


def test_decode_graph_only():
    command = serve.serve_command({"runtime": "plugin", "mode": "decode-graph"})
    config = json.loads(command[command.index("--compilation-config") + 1])
    assert config == {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2]}
    assert "--cudagraph-metrics" in command and "--enforce-eager" not in command


def test_full_curve_graph_sizes():
    command = serve.serve_command({"runtime": "plugin", "mode": "graph"})
    config = json.loads(command[command.index("--compilation-config") + 1])
    assert config["cudagraph_capture_sizes"] == list(serve.CURVE_CONCURRENCY) == [1, 2, 4, 16]


@pytest.mark.parametrize("serial_only", [False, True])
def test_mini_four_user_check_on_first_start_only(tmp_path, monkeypatch, serial_only):
    captures = []
    gate = Barrier(4, timeout=5)
    root = tmp_path / "graph"
    log = root / "engine-0/logs/server.log"

    @contextmanager
    def server(trial, out, engine):
        command = serve.serve_command(trial)
        captures.append(json.loads(command[command.index("--compilation-config") + 1])["cudagraph_capture_sizes"])
        (out / "logs").mkdir()
        (out / "logs/server.log").touch()
        yield dict(engine=engine, mode_requested=trial["mode"])

    def checks(out, index, first, full):
        append(out / "accuracy.jsonl", dict(case="A-vs-AB", expected={}, verdict="pass"))

    def stream(tokens, length, case):
        slot = 0
        if "-c" in case:
            assert case.startswith("1024-c4-")
            slot = int(case.split("-")[-1])
            gate.wait()  # A serial client cannot satisfy the barrier.
            if not slot:
                with log.open("a", encoding="utf-8") as handle:
                    handle.write("| 4 | 4 | 0 | FULL | 90 |\n")
        start, first, last = slot / 100, 1 + slot / 10, 13 + slot / 5
        return dict(status="pass", done=True, finish_reason="length", prompt_id=case, prompt_token_ids=tokens,
                    input_tokens=len(tokens), output_tokens=length, output_token_ids=[2] * length,
                    error=None, token_events=length, first_event_tokens=1, start=start, first=first, last=last,
                    end=16 - slot / 2, ttft_s=first - start, tpot_s=(last - first) / 127)

    monkeypatch.setattr(bench, "checkpoint_check", lambda *a, **k: [])
    monkeypatch.setattr(bench, "build_identity", lambda: dict(build_sha256="a" * 64))
    monkeypatch.setattr(bench, "checks", checks)
    monkeypatch.setattr(serve, "serving", server)
    monkeypatch.setattr(serve, "application", lambda group, only: [dict(case=group, verdict="fail")])
    monkeypatch.setattr(serve, "prompt_tokens", lambda text: [ord(c) for c in text])
    monkeypatch.setattr(serve, "stream_request", stream)
    for i in (0, 1):
        bench.run(root, tmp_path, "decode-graph", True, engine=i, serial_only=serial_only)
        assert len(rows(root / f"engine-{i}/requests.jsonl")) == 5
        assert len(rows(root / f"engine-{i}/warmups.jsonl")) == 3
    assert captures == [([1, 2] if serial_only else [1, 2, 4]), [1, 2]]
    assert read(root / "config.json").get("concurrent_users", []) == ([] if serial_only else [4])
    assert not (root / "engine-1/concurrent.jsonl").exists()
    report = read(root / "result.json")
    assert report["failed_application_cases"]
    serial, *loads = report["metrics"]
    assert serial["requests"] == 10 and serial["concurrency"] == 1
    out = root / "engine-0"
    raw = rows(out / "concurrent.jsonl")
    if serial_only:
        assert not loads and not raw
        return
    assert [r["prompt_id"] for r in raw] == [f"1024-c4-{i}" for i in range(4)]
    assert loads == read(out / "metrics.json")[1:]
    result, = loads
    assert result["successes"] == result["concurrency"] == 4
    assert result["aggregate_tps"] == 4 * 128 / 16
    assert result["elapsed_s"] == 16 and result["full_graph_steps"] == 90
    assert result["user_decode_tps"] == pytest.approx([127 / (12 + i / 10) for i in range(4)])
    assert result["user_ttft_ms"] == pytest.approx([1000, 1090, 1180, 1270])
    assert result["user_total_s"] == pytest.approx([16, 15.49, 14.98, 14.47])
    assert result["decode_overlap_s"] == pytest.approx(13 - 1.3)

    # No performance claims when even one stream is invalid or starts decoding too late.
    late = dict(raw[-1], start=12, first=13, last=26, end=28, ttft_s=1, tpot_s=13 / 127)
    for batch in (raw[:-1], [*raw[:-1], dict(raw[-1], status="failed")],
                  [*raw[:-1], dict(raw[-1], prompt_id=raw[0]["prompt_id"])], [*raw[:-1], late]):
        save_rows(out / "concurrent.jsonl", batch)
        invalid, = bench.concurrent_metrics(out, (4,))
        assert "error" in invalid
        assert not {"aggregate_tps", "decode_tps", "user_decode_tps", "user_ttft_ms",
                    "user_total_s", "decode_overlap_s", "elapsed_s"}.intersection(invalid)


def test_mini_cache_alignment_uses_live_group_sizes():
    cache = dict(block_size=16, effective_attention_block_size=64, cache_hit_alignment_tokens=None)
    block = serve.mini_cache_alignment(cache)
    assert [(n - 1) // block * block for n in (130, 1023, 1024, 1025)] == [128, 960, 960, 1024]
    assert serve.mini_cache_alignment(dict(cache, cache_hit_alignment_tokens=16)) == 16
    with pytest.raises(ValueError, match="alignment"):
        serve.mini_cache_alignment({"block_size": 16})


@pytest.fixture
def matched(tmp_path, monkeypatch):
    monkeypatch.setattr(serve, "prompt_tokens", lambda s: [1 + bench.PROMPTS.index(s)])
    for mode in ("eager", "decode-graph"):
        root = tmp_path / mode
        save(root / "config.json", {"mode": mode, "image": "fixture"})
        save(root / "result.json", {"fresh_starts": 2, "failed_application_cases": ["screening-6"]})

        def fake(tokens, length, identifier):
            return dict(status="pass", done=True, finish_reason="length", ttft_s=.1, tpot_s=.2 if mode == "eager" else .1,
                        first_event_tokens=1, prompt_token_ids=tokens, output_token_ids=[3] * length,
                        input_tokens=len(tokens), output_tokens=length, prompt_id=identifier, start=0, end=1)

        monkeypatch.setattr(serve, "stream_request", fake)
        for i in range(2):
            engine = root / f"engine-{i}"
            save(engine / "dispatch.json", {"server_pid": i + 10, "engine": i, "mode_requested": mode,
                                            "full_graph_counts": {"1": 100}, "graph_replay_verified": True})
            bench.measure(engine, i)
            assert len(rows(engine / "warmups.jsonl")) == 3
    return tmp_path / "eager", tmp_path / "decode-graph"


def test_timing_stays_diagnostic(matched):
    result = bench.compare(*matched)
    assert result["pairs"] == result["identical_outputs"] == 10
    assert result["ratio"] == 2 and result["verdict"] == "diagnostic"
    assert result["runs"]["eager"]["application_failures"] == ["screening-6"]
    path = matched[1] / "engine-1/dispatch.json"
    save(path, dict(read(path), full_graph_counts={}))
    assert not bench.compare(*matched)["replay_verified"]


def test_launch_comparison_changes_one_variable(matched):
    base, candidate = matched
    path = candidate / "config.json"
    save(path, dict(read(path), mini_expert_warps=2))
    with pytest.raises(ValueError, match="only"):
        bench.compare(*matched)
    save(base / "config.json", dict(read(base / "config.json"), mode="decode-graph"))
    for dispatch in base.glob("engine-*/dispatch.json"):
        save(dispatch, dict(read(dispatch), mode_requested="decode-graph"))
    result = bench.compare(*matched)
    assert result["replay_verified"] and set(result["runs"]) == {"decode-graph", "decode-graph-2warps"}
    save(dispatch, dict(read(dispatch), graph_replay_verified=False))
    assert not bench.compare(*matched)["replay_verified"]


def test_projection_pair_requires_verified_builds_and_streams(matched):
    for j, root in enumerate(matched):
        sha = ("a" if not j else "b") * 64
        path = root / "config.json"
        save(path, dict(read(path), mode="decode-graph", mini_expert_warps=2, build_sha256=sha,
                        mini_projection="direct-32x64+compact-32x64" if j else "grouped"))
        for dispatch in root.glob("engine-*/dispatch.json"):
            save(dispatch, dict(read(dispatch), mode_requested="decode-graph", build_sha256=sha,
                                full_graph_counts={"1": 889}, prefix_cache=False))
            for name in ("requests", "warmups"):
                stream = dispatch.parent / f"{name}.jsonl"
                save_rows(stream, [dict(r, first=.1, last=.1 + 127 * r["tpot_s"], end=26, token_events=128,
                                        error=None) for r in rows(stream)])
    result = bench.compare(*matched)
    assert result["ratio"] == 2 and result["token_mismatches"] == 0
    assert result["change"] == {"mini_projection": ["grouped", "direct-32x64+compact-32x64"]}
    assert result["runs"]["candidate"]["build_sha256"] == "b" * 64
    original = read(dispatch)
    initial = read(path)
    save(path, dict(initial, mini_linear=[[0, 128, 2304, 16, 2, True]]))
    with pytest.raises(ValueError, match="only"):
        bench.compare(*matched)
    save(path, dict(read(path), mini_projection="grouped"))
    assert list(bench.compare(*matched)["change"]) == ["mini_linear"]
    save(path, dict(read(path), mini_decode_waves=3))
    with pytest.raises(ValueError, match="only"):
        bench.compare(*matched)
    save(path, dict(initial, mini_projection="grouped", mini_decode_waves=3))
    assert bench.compare(*matched)["change"] == {"mini_decode_waves": [None, 3]}
    save(path, initial)
    for edit in (dict(graph_replay_verified=False), dict(full_graph_counts={"2": 1016}),
                 dict(build_sha256="a" * 64), dict(prefix_cache=True)):
        save(dispatch, dict(original, **edit))
        with pytest.raises(ValueError):
            bench.compare(*matched)
    save(dispatch, original)
    data = rows(stream)
    for edit in (dict(done=False), dict(token_events=1), dict(last=0), dict(output_tokens=127)):
        save_rows(stream, [dict(data[0], **edit)] + data[1:])
        with pytest.raises(ValueError, match="Incomplete"):
            bench.compare(*matched)
    save_rows(stream, data)
    save(path, dict(read(path), build_sha256="a" * 64))
    with pytest.raises(ValueError, match="hashes"):
        bench.compare(*matched)


def test_single_projection_spec():
    assert stage.projection_spec("grouped") is None
    assert stage.projection_spec("direct-16x32+compact-64x128") == (("direct", 16, 32), ("compact", 64, 128))
    for invalid in ("", "direct-32x64", "compact-32x256+direct-16x32", "vector-16x64+compact-32x64"):
        with pytest.raises(ValueError):
            stage.projection_spec(invalid)
    with pytest.raises(ValueError):
        stage.projection_spec("packed-32x64+direct-16x64")
    assert stage.projection_spec("lut-32x64+packed-16x32") == (("lut", 32, 64), ("packed", 16, 32))


def test_weight_code_conversions():
    import struct
    from cdna2 import reference
    for code in range(16):
        mag = (-932957680 >> ((code & 7) * 4)) & 15
        assert mag * (-.5 if code >= 8 else .5) == reference.e2m1(code)
    for code in range(256):
        bits = ((code & 127) << 7) | ((code & 128) << 8)
        value, = struct.unpack("<e", struct.pack("<H", bits))
        if code & 127 != 127:
            assert value * 256 == reference.e4m3fn(code)


def test_linear_shapes_and_families():
    normal = [0, 128, 2304, 16, 2, True]
    loop = [3, 64, 4608, 32, 1, False]
    assert stage.linear_plan([normal]) == {(0, 128, 2304): (16, 2, True)}
    assert stage.linear_plan([loop]) == {(3, 64, 4608): (32, 1, False)}
    assert len(stage.linear_plan([normal, loop])) == 2
    for bad in ([normal, normal], [loop[:5] + [True]], [normal[:5] + [1]],
                [[0, 128, 4096, 16, 2, True]], []):
        with pytest.raises(ValueError):
            stage.linear_plan(bad)


def test_tuning_preserves_stock_sources(tmp_path, stock_backend):
    baseline = stock_backend
    graph = tmp_path / "graph-control"
    stage.assemble(graph, mini_expert_warps=2)
    assert {name for name in baseline if (graph / name).read_text(encoding="utf8") != baseline[name]} == {
        "__init__.py", "ops/cdna2.py"}
    stage.assemble(tmp_path / "measured", mini_expert_warps=2, mini_projection="lut-32x128+lut-32x64",
                   mini_linear=read(stage.ROOT / "scripts/mini-mi210-linear.json"), mini_decode_waves=3)
    stage.check_tree(tmp_path / "measured", "measured")
    assert stage.stock_sources() == baseline


def test_draft_verification_uses_staged_source(tmp_path, stock_backend, monkeypatch):
    monkeypatch.setattr(backend, "STOCK", tmp_path / "absent")
    draft = tmp_path / "dspark.py"
    draft.write_text(stock_backend[draft.name], encoding="utf-8")
    assert backend.stock_module(tmp_path, draft.name) == stock_backend[draft.name]
    draft.write_text("# changed")
    with pytest.raises(ValueError, match="source drift"):
        backend.stock_module(tmp_path, draft.name)


def test_expert_launch_guard():
    with pytest.raises(ValueError, match="occupancy"):
        stage.assemble(None, 2, mini_decode_waves=3)
    source = "    _grouped_mm[grid](\n        num_warps=4,\n    )"
    assert "n == 2304 and k in (1152, 2304) else 4" in stage.tune_mini_experts(source)
    with pytest.raises(ValueError):
        stage.tune_mini_experts(source + source)


def test_unmatched_evidence(matched):
    path = matched[1] / "engine-1/requests.jsonl"
    data = rows(path)
    data[2]["output_token_ids"][0] += 1
    save_rows(path, data)
    assert bench.compare(*matched)["identical_outputs"] == 9
    data[2]["prompt_token_ids"][0] += 1
    save_rows(path, data)
    with pytest.raises(ValueError, match="do not match"):
        bench.compare(*matched)
    save_rows(path, data[:-1])
    with pytest.raises(ValueError, match="Incomplete"):
        bench.compare(*matched)


def test_reject_incomplete_warmup_and_invalid_times(matched):
    path = matched[0] / "engine-0/warmups.jsonl"
    data = rows(path)
    save_rows(path, data[1:])
    with pytest.raises(ValueError, match="Incomplete warmups"):
        bench.compare(*matched)
    data[0]["ttft_s"] = 0
    save_rows(path, data)
    with pytest.raises(ValueError, match="Incomplete warmups"):
        bench.compare(*matched)


def test_reject_reused_held_out_prompt(matched):
    for root in matched:
        for name in ("warmups.jsonl", "requests.jsonl"):
            path = root / "engine-1" / name
            save_rows(path, [dict(r, prompt_token_ids=[1] * 1024) for r in rows(path)])
    with pytest.raises(ValueError, match="held-out"):
        bench.compare(*matched)


def test_decode_comparison_keeps_all_positions_and_stream(tmp_path, monkeypatch):
    def teacher(prompts, *, details):
        assert prompts == [[3, 4, 5, 6]] and details
        return [([-.8, -.47, -.1], [[(4, -.8)], [(5, -.47)], [(7, -.09)]])]

    monkeypatch.setattr(serve, "teacher", teacher)
    monkeypatch.setattr(serve, "greedy_batch", lambda prompts: [{"token_ids": [5, 6], "logprobs": [-.5, -.1]}])
    monkeypatch.setattr(serve, "stream_request", lambda *args: dict(status="pass", output_token_ids=[5, 6]))
    result = serve.decode_consistency(tmp_path, [3, 4])
    assert read(tmp_path / "result.json") == result
    assert result["stream_match"] and result["max_difference"] == pytest.approx(.03)
    assert [r["position"] for r in result["checks"] if not r["passed"]] == [1, 2]
    assert result["checks"][1]["teacher_top"] == 7
