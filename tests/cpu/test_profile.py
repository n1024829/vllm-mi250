"""Replay measured request and Kineto formats without importing torch."""

import gzip
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from vllm_cdna2 import profile, serve
from vllm_cdna2.io import read, rows, save_rows
from vllm_cdna2.models.inkling2.cache import validate_loop_config


def trace_file(directory, phase, steps, durations):
    events = [{"ph": "X", "cat": "user_annotation", "name": step} for step in steps]
    events += [{"ph": "X", "cat": "kernel", "name": name, "dur": us} for name, us in durations]
    events.append({"ph": "X", "cat": "cpu_op", "name": "aten::mm", "dur": 100000})
    directory.mkdir(exist_ok=True)
    path = directory / f"{phase}_rank0.123.pt.trace.json.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump({"traceEvents": events}, handle)
    return path


@pytest.fixture
def capture(tmp_path, monkeypatch):
    sessions = []
    monkeypatch.setattr(serve, "prompt_tokens", lambda _: [10, 20])

    def control(path, data, **_):
        if path == "/start_profile":
            sessions.append(data)
            return
        assert path == "/stop_profile"
        phase = sessions[-1]["profile_prefix"]
        if phase == "prefill":
            trace_file(
                tmp_path / "traces",
                phase,
                ["execute_context_1(512)_generation_0(0)", "execute_context_1(1)_generation_0(0)"],
                [("_grouped_mm", 100), ("_grouped_mm", 200), ("_quantize_rows", 100)],
            )
        else:
            trace_file(
                tmp_path / "traces",
                phase,
                ["execute_context_0(0)_generation_1(1)"] * 3,
                [("_rel_attention_kernel", 20)],
            )

    monkeypatch.setattr(serve, "call", control)

    def request(tokens, length, case):
        # Artificially slow traced and warmup requests must stay out of the rates.
        scale = 1 if case.startswith("timing-") else 100
        return {
            "prompt_id": case,
            "status": "pass",
            "input_tokens": len(tokens),
            "output_tokens": length,
            "prompt_token_ids": tokens,
            "ttft_s": 0.5 * scale,
            "tpot_s": 0.125 * scale,
            "first_event_tokens": 1,
        }

    monkeypatch.setattr(serve, "stream_request", request)
    return tmp_path, sessions


def test_measurement_and_offline_report(capture):
    directory, sessions = capture
    result = profile.collect(directory, 513, 4, 3)
    assert result == read(directory / "profile.json") == profile.analyse(directory)
    assert profile.render(read(directory / "profile.json")) == profile.render(result)
    prefill, decode = (result["phases"][p] for p in ("prefill", "decode"))
    assert prefill["tokens_per_s"] == 1026 and decode["tokens_per_s"] == 8
    assert prefill["kernels"][0] == {
        "name": "_grouped_mm",
        "operation": "experts",
        "calls": 2,
        "total_ms": 0.3,
        "share_pct": 75.0,
    }
    assert decode["kernels"][0]["name"] == "_rel_attention_kernel"
    assert sessions == [
        {"profile_prefix": "prefill", "delay_iterations": 0},
        {"profile_prefix": "decode", "delay_iterations": 3},
    ]
    output = subprocess.check_output(
        [sys.executable, "-m", "vllm_cdna2.profile", "report", str(directory)], text=True
    )
    assert "PREFILL  1026.0" in output and "DECODE  8.0" in output


def test_empty_steps_and_overlapping_kernel_intervals(tmp_path):
    path = trace_file(
        tmp_path,
        "decode",
        ["execute_context_0(0)_generation_1(1)", "execute_context_0(0)_generation_0(0)"],
        [("a", 10), ("b", 4), ("c", 5)],
    )
    with gzip.open(path, "rt") as handle:
        trace = json.load(handle)
    for event, ts in zip((e for e in trace["traceEvents"] if e["cat"] == "kernel"), [0, 1, 15], strict=True):
        event["ts"] = ts
    with gzip.open(path, "wt") as handle:
        json.dump(trace, handle)
    result = profile.trace_summary(path, "decode", 1)
    assert result["empty_steps"] == 1 and result["uncovered_pct"] == 25
    assert result["scheduled_tokens"] == 1 and result["kernel_span_ms"] == 0.02
    with pytest.raises(ValueError, match="expected 2"):
        profile.trace_summary(path, "decode", 2)
    with pytest.raises(ValueError, match="Unexpected prefill"):
        profile.trace_summary(path, "prefill", 1)


@pytest.mark.parametrize(
    "steps,kernels,reason",
    [
        (["execute_context_1(10)_generation_1(1)"], [("mixed", 3)], "Unexpected decode"),
        (["execute_context_0(0)_generation_1(1)"], [], "No timed GPU"),
        (["execute_context_0(0)_generation_1(1)"], [("bad", -1)], "Invalid GPU"),
        ([], [("startup_only", 200)], "0 scheduled tokens"),
    ],
)
def test_incomplete_or_contaminated_trace(tmp_path, steps, kernels, reason):
    path = trace_file(tmp_path, "decode", steps, kernels)
    with pytest.raises(ValueError, match=reason):
        profile.kernel_table(path, "decode", 1)


def test_trace_request_failure_stops_profiler(capture, monkeypatch):
    directory, _ = capture
    original = serve.stream_request
    calls = []
    monkeypatch.setattr(serve, "call", lambda path, data, **kwargs: calls.append(path))

    def request(tokens, size, label):
        if label.startswith("trace-"):
            raise TimeoutError("stream interrupted")
        return original(tokens, size, label)

    monkeypatch.setattr(serve, "stream_request", request)
    with pytest.raises(TimeoutError):
        profile.collect(directory, 16, 4, 2)
    assert calls == ["/start_profile", "/stop_profile"]
    assert not (directory / "profile.json").exists()


def test_reject_missing_requests_and_unusable_timing(capture):
    directory, _ = capture
    profile.collect(directory, 513, 4, 3)
    path = directory / "profile-requests.jsonl"
    samples = rows(path)
    save_rows(path, samples[:-1])
    with pytest.raises(ValueError, match="Incomplete"):
        profile.analyse(directory)
    samples[1]["first_event_tokens"] = 2
    save_rows(path, samples)
    with pytest.raises(ValueError, match="distinct first token"):
        profile.analyse(directory)


@pytest.mark.parametrize("sizes", [(0, 2, 3), (128, 1, 3), (128, 16, 1), (4095, 2, 3)])
def test_profiling_workload_limits(sizes):
    with pytest.raises(ValueError):
        profile.workload(*sizes)


def test_loop_backend_rejects_shared_or_misaligned_caches():
    config = SimpleNamespace(
        loop_core_layers=range(6, 18), n_layers_per_attn_res_block=6, loop_share_cache=False
    )
    validate_loop_config(config)
    config.loop_share_cache = True
    with pytest.raises(ValueError, match="loop_share_cache"):
        validate_loop_config(config)
    config.loop_share_cache = False
    config.loop_core_layers = range(7, 19)
    with pytest.raises(ValueError, match="aligned"):
        validate_loop_config(config)
