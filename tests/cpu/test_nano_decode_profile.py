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


def test_summary_from_path_hashes_without_raw_trace(tmp_path):
    path = tmp_path / "trace.json"
    path.write_text(json.dumps({"traceEvents": events(correlated=False)}))
    summary = dp.summary_from_path(path)
    assert len(summary["trace_sha256"]) == 64
    assert summary["trace_bytes"] == path.stat().st_size
    assert summary["diagnostic_only"] is True
    path.write_bytes(b"x" * (dp.MAX_TRACE_BYTES + 1))
    with pytest.raises(ValueError, match="size"):
        dp.summary_from_path(path)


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
