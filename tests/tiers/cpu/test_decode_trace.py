"""No profiler, torch or device required for Kineto evidence checks."""

import gzip
import json

import pytest

from cdna2.io import read, save, sha
from scripts.mi210 import decode_trace as trace


@pytest.mark.parametrize("method,steps,extra", [("none", 127, 0), ("dspark", 64, 63),
                                                 ("dspark", 128, 127)])
def test_decode_graph_evidence(tmp_path, method, steps, extra):
    path = trace.fake_trace(tmp_path, method, steps)
    result = trace.summarize(tmp_path, method, steps=steps, emitted=127)
    assert result["trace_sha256"] == sha(path)
    assert result["synthetic"] is True
    assert result["scheduled_replays"] == result["steps"] == steps
    assert result["scheduled_tokens"] == steps * (8 if method == "dspark" else 1)
    assert result["graph_launches"] == steps + extra and result["extra_launches"] == extra
    assert result["kernel_calls"] == steps*4 + extra
    expected = (steps * 32 + extra * 10) / 1000
    assert result["kernel_ms"] == pytest.approx(expected)
    assert result["kernel_ms_per_token"] == pytest.approx(expected / 127)
    assert result["kernel_ms_per_step"] == pytest.approx(expected / steps)
    assert result["overlap_ms"] == pytest.approx(0)
    assert result["busy_ms"] == pytest.approx(expected)
    assert result["uncovered_ms_per_token"] == pytest.approx(result["uncovered_ms"] / 127)
    roles = result["roles"]
    assert result["kernels"]["_grouped_mm"] == roles["grouped"]
    assert result["kernels"]["_quantize_rows"] == roles["quantisation"]
    assert set(roles) == set(trace.ROLES)
    assert roles["draft"]["calls"] == extra
    for role in ("quantisation", "grouped", "linear", "attention"):
        assert roles[role]["calls"] == steps
        assert roles[role]["ms_per_token"] == pytest.approx(steps * .008 / 127)
    assert sum(v["share_pct"] for v in roles.values()) == pytest.approx(100)


def test_compressed_overlapping_intervals_and_empty_steps(tmp_path):
    path = tmp_path / "traces" / "decode_private.pt.trace.json.gz"
    path.parent.mkdir()
    events = [
        dict(ph="X", cat="user_annotation", name="execute_context_0(0)_generation_1(8)", ts=0, dur=4),
        dict(ph="X", cat="runtime", name="cudaGraphLaunch_v10000", ts=2),
        # Asynchronous kernels can outlive the host annotation.
        dict(ph="X", cat="kernel", name="_grouped_linear_kernel.kd", ts=5, dur=10),
        dict(ph="X", cat="kernel", name="_split_combine_kernel.kd", ts=6, dur=4),
        dict(ph="X", cat="kernel", name="_combine_sampled_and_draft_tokens_kernel.kd", ts=20, dur=5),
        dict(ph="X", cat="user_annotation", name="execute_context_0(0)_generation_0(0)", ts=32, dur=1),
    ]
    with gzip.open(path, "wt", encoding="utf-8") as output:
        json.dump({"traceEvents": events[::-1]}, output)
    result = trace.summarize(tmp_path, "dspark", steps=1, emitted=7)
    assert result["synthetic"] is False
    assert result["trace_sha256"] == sha(path)
    assert result["kernel_ms"] == pytest.approx(.019)
    assert result["kernel_span_ms"] == pytest.approx(.020)
    assert result["overlap_ms"] == pytest.approx(.004)
    assert result["uncovered_pct"] == 25
    assert result["busy_ms_per_token"] == pytest.approx(.015 / 7)
    assert result["empty_steps"] == 1 and result["extra_launches"] == 0
    for role in ("linear", "attention", "other"):
        assert result["roles"][role]["calls"] == 1


def test_public_fields_do_not_include_trace_identifiers(tmp_path):
    path = trace.fake_trace(tmp_path, "none", 1)
    payload = read(path)
    private = "private-host-prompt-source"
    for i in range(300):
        payload["traceEvents"].append(dict(ph="X", cat="kernel", name=f"{private}-{i}",
                                            ts=55 + i, dur=1, args={"path": private}))
    save(path, payload)
    result = trace.summarize(tmp_path, "none", steps=1, emitted=1)
    text = json.dumps(result, allow_nan=False)
    assert len(text) < 8192 and private not in text and path.name not in text
    assert result["roles"]["other"]["calls"] == 300


@pytest.mark.parametrize("alter", [
    lambda e: e[0].update(name="execute_context_1(512)_generation_0(0)"),
    lambda e: e[0].update(name="execute_context_1(23)_generation_1(8)"),
    lambda e: e[0].update(name="execute_context_0(0)_generation_1(1)"),
    lambda e: e[0].update(name="execute_context_0(0)_generation_2(8)"),
    lambda e: e[0].update(dur=120),
    lambda e: e[0].pop("ts"),
    lambda e: e[1].update(name="hipGraphCapture"),
    lambda e: e[1].update(cat="user_annotation"),
    lambda e: e[1].update(ts=20),  # End of first annotation, outside its interval.
    lambda e: e[1].update(ts=105),  # Two launches on second step, none on first.
    lambda e: e[1].update(tid=23),
    lambda e: e[2].update(pid=42),
    lambda e: e[2].update(dur=-1),
    lambda e: e[2].update(dur=0),
    lambda e: e[2].update(dur=True),
    lambda e: e[2].update(ts=float("inf")),
    lambda e: e[2].update(dur=float("nan")),
    lambda e: e[2].update(name=""),
    lambda e: e[2].pop("ts"),
    lambda e: e.extend([dict(e[0], name="execute_context_bad")]),
])
def test_invalid_trace_never_earns_replay(tmp_path, alter):
    path = trace.fake_trace(tmp_path, "dspark", 2)
    data = read(path)
    alter(data["traceEvents"])
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        trace.summarize(tmp_path, "dspark", steps=2, emitted=9)


def test_empty_or_extra_worker_and_missing_kernels(tmp_path):
    with pytest.raises(ValueError, match="exactly one"):
        trace.summarize(tmp_path, "none", steps=1, emitted=1)
    path = trace.fake_trace(tmp_path, "none", 1)
    data = read(path)
    save(path, dict(data, synthetic=0))
    with pytest.raises(ValueError, match="Kineto events"):
        trace.summarize(tmp_path, "none", steps=1, emitted=1)
    save(path, dict(traceEvents=data["traceEvents"][:2]))
    with pytest.raises(ValueError, match="GPU kernels"):
        trace.summarize(tmp_path, "none", steps=1, emitted=1)
    save(path, dict(traceEvents=data["traceEvents"] + [data["traceEvents"][1]]))
    with pytest.raises(ValueError, match="launch count"):
        trace.summarize(tmp_path, "none", steps=1, emitted=1)
    save(path.with_name("decode_extra.pt.trace.json"), data)
    with pytest.raises(ValueError, match="exactly one"):
        trace.summarize(tmp_path, "none", steps=1, emitted=1)


@pytest.mark.parametrize("method,steps,emitted", [("none", 2, 1), ("dspark", 1, 9), ("dspark", 0, 1),
                                                  ("none", True, 1), ("other", 1, 1), ("none", 1, True)])
def test_invalid_geometry(tmp_path, method, steps, emitted):
    with pytest.raises(ValueError, match="Invalid decode"):
        trace.summarize(tmp_path, method, steps=steps, emitted=emitted)
