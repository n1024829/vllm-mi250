"""Bounded Kineto profile summary parsing without torch or a GPU."""

import json

import pytest

from vllm_cdna2.models.mistral5_nano import decode_profile as dp


def events(*, correlated=True, gaps=True):
    rows = [
        {"ph": "X", "cat": "user_annotation", "name": dp.STEP_LABEL, "ts": 0, "dur": 100},
        {"ph": "X", "cat": "kernel", "name": "gemm_f16", "ts": 10, "dur": 20},
        {"ph": "X", "cat": "kernel", "name": "rms_norm_kernel", "ts": 25, "dur": 10},
    ]
    if gaps:
        rows.append({"ph": "X", "cat": "kernel", "name": "triton_attention", "ts": 45, "dur": 5})
    if correlated:
        rows[1]["args"] = {"correlation": 7}
        rows[2]["args"] = {"correlation": 7}
        rows.append(
            {
                "ph": "X",
                "cat": "hip_runtime",
                "name": "hipLaunchKernel",
                "ts": 8,
                "dur": 1,
                "args": {"correlation": 7},
            }
        )
        if gaps:
            rows[3]["args"] = {"correlation": 8}
            rows.append(
                {
                    "ph": "X",
                    "cat": "hip_runtime",
                    "name": "hipGraphLaunch",
                    "ts": 43,
                    "dur": 1,
                    "args": {"correlation": 8},
                }
            )
    else:
        for row in rows[1:]:
            row.setdefault("args", {}).pop("correlation", None)
    return rows


def test_analyse_union_gaps_families_and_top_kernels():
    summary = dp.analyse_events(events(correlated=True))
    assert summary["available"] is True and summary["launch_mode"] == "correlated"
    assert summary["kernel_count"] == 3
    assert summary["kernel_span_us"] == 40  # 10..50
    assert summary["busy_us"] == 30  # 10..35 union plus 45..50
    assert summary["uncovered_us"] == 10 and summary["gaps_us"] == 10
    assert summary["gap_count"] == 1 and summary["gaps"][0] == {"start_us": 25.0, "duration_us": 10.0}
    assert summary["host_step_us"] == 100
    assert summary["families"]["gemm"]["launches"] == 1
    assert summary["families"]["attention"]["launches"] == 1
    assert summary["top_kernels"][0] == {"kernel": "gemm_f16", "launches": 1, "summed_us": 20.0}
    assert set(summary["groups"]) == {"launch:hipLaunchKernel", "graph-launch"}


def test_analyse_graph_fallback_without_correlation():
    summary = dp.analyse_events(events(correlated=False))
    assert summary["launch_mode"] == "graph-fallback"
    assert set(summary["groups"]) == {"graph-fallback"}
    assert summary["busy_us"] == 30 and summary["uncovered_us"] == 10


def test_analyse_rejects_missing_or_malformed_activity():
    with pytest.raises(ValueError, match="labelled"):
        dp.analyse_events([{"ph": "X", "cat": "kernel", "name": "k", "ts": 0, "dur": 1}])
    rows = events()
    rows[1]["dur"] = -1
    with pytest.raises(ValueError, match="Invalid"):
        dp.analyse_events(rows)
    with pytest.raises(ValueError, match="event count"):
        dp.analyse_events([])


def test_summary_from_path_hashes_without_raw_trace(tmp_path, monkeypatch):
    path = tmp_path / "trace.json"
    path.write_text(json.dumps({"traceEvents": events(correlated=False)}))
    summary = dp.summary_from_path(path)
    assert len(summary["trace_sha256"]) == 64
    assert summary["trace_bytes"] == path.stat().st_size
    assert summary["diagnostic_only"] is True
    size = path.stat().st_size
    monkeypatch.setattr(dp, "MAX_TRACE_BYTES", size - 1)
    with pytest.raises(ValueError, match=rf"size {size} outside bound {size - 1}"):
        dp.summary_from_path(path)


def test_trace_bounds_are_large_and_report_actual_counts(monkeypatch, tmp_path):
    assert dp.MAX_TRACE_BYTES == 2 * 1024 * 1024 * 1024
    assert dp.MAX_EVENTS == 8_000_000
    assert dp.MAX_KERNELS == 2_000_000
    rows = events(correlated=False)
    monkeypatch.setattr(dp, "MAX_EVENTS", len(rows) - 1)
    with pytest.raises(ValueError) as exc:
        dp.analyse_events(rows)
    assert f"event count {len(rows)} > {len(rows) - 1}" in str(exc.value)
    monkeypatch.setattr(dp, "MAX_EVENTS", 8_000_000)
    monkeypatch.setattr(dp, "MAX_KERNELS", 1)
    with pytest.raises(ValueError) as exc:
        dp.analyse_events(rows)
    assert "Too many Kineto device events 2 > 1" in str(exc.value)
    monkeypatch.setattr(dp, "MAX_KERNELS", 2_000_000)
    path = tmp_path / "trace.json"
    path.write_text(json.dumps({"traceEvents": rows}))
    size = path.stat().st_size
    monkeypatch.setattr(dp, "MAX_TRACE_BYTES", size - 1)
    with pytest.raises(ValueError) as exc:
        dp.summary_from_path(path)
    assert f"trace size {size} outside bound {size - 1}" in str(exc.value)


def test_validate_profile_available_unavailable_and_tampering(tmp_path):
    trace = tmp_path / "trace.json"
    trace.write_text(json.dumps({"traceEvents": events(correlated=False)}))
    valid = dp.summary_from_path(trace)
    dp.validate_profile(valid)
    dp.validate_profile({"available": False, "reason": "RuntimeError: unavailable"})
    for bad, match in [
        ({"available": False, "reason": ""}, "reason"),
        ({"available": False, "reason": "x", "busy_us": 1}, "must not carry"),
        ({**valid, "trace_sha256": "z" * 64}, "trace hash"),
        ({**valid, "busy_us": valid["kernel_span_us"] + 1}, "union bounds"),
        ({key: value for key, value in valid.items() if key != "families"}, "profile summary"),
    ]:
        with pytest.raises(ValueError, match=match):
            dp.validate_profile(bad)
    assert dp.unavailable(ValueError("broken")) == {
        "available": False,
        "reason": "ValueError: broken",
    }


def test_collect_warmup_handles_asynchronous_empty_steps_and_rejects_stalls():
    # vLLM 0.35 async scheduling returns [] while the batch queue fills.
    queue = [[], [{"id": "r"}], [], [{"id": "r"}], [{"id": "r"}]]
    steps = []

    def step():
        row = queue.pop(0)
        steps.append(row)
        return row

    def consume(rows, current):
        assert rows == [{"id": "r"}]
        return [*current, 100 + len(current)]

    result, info = dp.collect_warmup(step, lambda: True, consume, target=3)
    assert result == [100, 101, 102]
    assert info == {"output_steps": 3, "empty_steps": 2, "steps": 5}
    assert len(steps) == 5

    with pytest.raises(ValueError, match="finished before decode"):
        dp.collect_warmup(lambda: [], lambda: False, consume, target=1)
    with pytest.raises(ValueError, match="Too many empty"):
        dp.collect_warmup(lambda: [], lambda: True, consume, target=1, max_empty=2)
    with pytest.raises(ValueError, match="budget exhausted"):
        dp.collect_warmup(lambda: [], lambda: True, consume, target=1, max_steps=2)
    with pytest.raises(ValueError, match="Missing profiled output"):
        dp.collect_warmup(lambda: None, lambda: True, consume, target=1)
    with pytest.raises(ValueError, match="no token"):
        dp.collect_warmup(lambda: [{"id": "r"}], lambda: True, lambda rows, current: list(current), target=1)


def test_consume_rows_rejects_request_prefix_and_malformed_outputs():
    from types import SimpleNamespace as NS

    row = NS(
        request_id="tag",
        prompt_token_ids=[1, 2],
        outputs=[NS(token_ids=[10, 11])],
    )
    assert dp._consume_profile_rows([row], "tag", [1, 2], [10]) == [10, 11]
    with pytest.raises(ValueError, match="Missing profiled output"):
        dp._consume_profile_rows([], "tag", [1, 2], [])
    with pytest.raises(ValueError, match="Unexpected profiled request output"):
        dp._consume_profile_rows([row, row], "tag", [1, 2], [])
    with pytest.raises(ValueError, match="Unexpected profiled request output"):
        dp._consume_profile_rows(
            [NS(request_id="other", prompt_token_ids=[1, 2], outputs=row.outputs)], "tag", [1, 2], []
        )
    with pytest.raises(ValueError, match="Unexpected profiled request output"):
        dp._consume_profile_rows(
            [NS(request_id="tag", prompt_token_ids=[1, 3], outputs=row.outputs)], "tag", [1, 2], []
        )
    with pytest.raises(ValueError, match="Missing profiled output"):
        dp._consume_profile_rows(
            [NS(request_id="tag", prompt_token_ids=[1, 2], outputs=[])], "tag", [1, 2], []
        )
    with pytest.raises(ValueError, match="Invalid profiled token ids"):
        dp._consume_profile_rows(
            [NS(request_id="tag", prompt_token_ids=[1, 2], outputs=[NS(token_ids=["x"])])], "tag", [1, 2], []
        )
    with pytest.raises(ValueError, match="Unexpected profiled output prefix"):
        dp._consume_profile_rows([row], "tag", [1, 2], [10, 99])
    with pytest.raises(ValueError, match="Invalid profiled token ids"):
        dp._consume_profile_rows(
            [NS(request_id="tag", prompt_token_ids=[1, 2], outputs=[NS(token_ids=[True])])], "tag", [1, 2], []
        )
    with pytest.raises(ValueError, match="Malformed profiled output"):
        dp._consume_profile_rows([object()], "tag", [1, 2], [])


def test_analyse_rejects_additional_malformed_traces():
    rows = events(correlated=False)
    with pytest.raises(ValueError, match="Malformed Kineto event"):
        dp.analyse_events(["bad"])
    with pytest.raises(ValueError, match="Missing Kineto event category"):
        dp.analyse_events([{"ph": "X", "name": "k", "ts": 0, "dur": 1}])
    with pytest.raises(ValueError, match="Malformed Kineto event args"):
        dp.analyse_events([{**rows[0], "args": []}])
    with pytest.raises(ValueError, match="Missing Kineto event name"):
        dp.analyse_events([{**rows[0], "name": ""}])
    with pytest.raises(ValueError, match="labelled"):
        dp.analyse_events([row for row in rows if row.get("cat") != "user_annotation"])
    labels = [dict(row) for row in rows]
    labels[0] = {**labels[0], "name": dp.STEP_LABEL}
    labels.append({**labels[0], "ts": 200})
    with pytest.raises(ValueError, match="labelled"):
        dp.analyse_events(labels)
    no_kernel = [row for row in rows if row.get("cat") != "kernel"]
    with pytest.raises(ValueError, match="labelled"):
        dp.analyse_events(no_kernel)


def test_summary_from_path_rejects_bad_json_and_missing_events(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{")
    with pytest.raises(ValueError, match="JSON"):
        dp.summary_from_path(path)
    path.write_text(json.dumps({"other": []}))
    with pytest.raises(ValueError, match="traceEvents"):
        dp.summary_from_path(path)
    path.write_text(json.dumps({"traceEvents": []}))
    with pytest.raises(ValueError, match="event count"):
        dp.summary_from_path(path)


def test_validate_profile_requires_explicit_diagnostic_marker():
    summary = {
        "available": True,
        "launch_mode": "graph-fallback",
        "kernel_count": 1,
        "busy_us": 1.0,
        "kernel_span_us": 1.0,
        "uncovered_us": 0.0,
        "gaps_us": 0.0,
        "gap_count": 0,
        "max_gap_us": 0.0,
        "gaps": [],
        "host_step_us": 2.0,
        "families": {"other": {"launches": 1, "summed_us": 1.0, "busy_us": 1.0}},
        "groups": {"graph-fallback": {"launches": 1, "busy_us": 1.0}},
        "top_kernels": [{"kernel": "k", "launches": 1, "summed_us": 1.0}],
        "trace_sha256": "a" * 64,
        "trace_bytes": 10,
    }
    with pytest.raises(ValueError, match="diagnostic only"):
        dp.validate_profile(summary)
    with pytest.raises(ValueError, match="decode step"):
        dp.validate_profile({**summary, "diagnostic_only": True, "decode_step_verified": False})


def test_validate_profile_requires_three_warmup_output_steps(tmp_path):
    trace = tmp_path / "trace.json"
    trace.write_text(json.dumps({"traceEvents": events(correlated=False)}))
    valid = dp.summary_from_path(trace)
    dp.validate_profile(valid)
    dp.validate_profile({**valid, "warmup": {"output_steps": 3, "empty_steps": 2, "steps": 5}})
    for warmup, match in [
        ({"output_steps": 2, "empty_steps": 0, "steps": 2}, "warmup"),
        ({"output_steps": 0, "empty_steps": 0, "steps": 0}, "warmup"),
        ({"output_steps": 3, "empty_steps": 2, "steps": 4}, "warmup"),
        ({"output_steps": 3, "empty_steps": -1, "steps": 2}, "warmup"),
        ({"output_steps": 3, "empty_steps": 0}, "warmup"),
    ]:
        with pytest.raises(ValueError, match=match):
            dp.validate_profile({**valid, "warmup": warmup})


def test_validate_profile_tolerates_tiny_negative_uncovered_fp(tmp_path):
    trace = tmp_path / "trace.json"
    trace.write_text(json.dumps({"traceEvents": events(correlated=False)}))
    valid = dp.summary_from_path(trace)
    dp.validate_profile({**valid, "uncovered_us": -1e-9})
    with pytest.raises(ValueError, match="uncovered_us"):
        dp.validate_profile({**valid, "uncovered_us": -1e-3})
