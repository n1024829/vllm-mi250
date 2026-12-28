"""Offline contract for Nano phase/component attribution, gaps and byte estimates."""

import copy
import json

import pytest

from vllm_cdna2.models.mistral5_nano import prefill_profile as pp
from vllm_cdna2.models.mistral5_nano import timeline_profile as tp


def decode_events(*, annotated=True, replay=False, gaps=True, components=("projections", "mxfp4_experts")):
    rows = [
        {"ph": "X", "cat": "user_annotation", "name": tp.STEP_LABEL, "tid": 1, "ts": 0, "dur": 100},
        {
            "ph": "X",
            "cat": "hip_runtime",
            "name": "hipLaunchKernel",
            "tid": 1,
            "ts": 9,
            "dur": 1,
            "args": {"correlation": 1},
        },
        {
            "ph": "X",
            "cat": "hip_runtime",
            "name": "hipLaunchKernel",
            "tid": 1,
            "ts": 39,
            "dur": 1,
            "args": {"correlation": 2},
        },
        {
            "ph": "X",
            "cat": "kernel",
            "name": "ordered_mv",
            "tid": 9,
            "ts": 10,
            "dur": 20,
            "args": {"correlation": 1},
        },
        {
            "ph": "X",
            "cat": "kernel",
            "name": "_expert_four",
            "tid": 9,
            "ts": 40,
            "dur": 10,
            "args": {"correlation": 2},
        },
    ]
    if annotated:
        rows.append(
            {
                "ph": "X",
                "cat": "user_annotation",
                "name": tp.component_label("projections"),
                "tid": 1,
                "ts": 5,
                "dur": 30,
            }
        )
        rows.append(
            {
                "ph": "X",
                "cat": "user_annotation",
                "name": tp.component_label("mxfp4_experts"),
                "tid": 1,
                "ts": 35,
                "dur": 20,
            }
        )
    if gaps:
        rows.append({"ph": "X", "cat": "kernel", "name": "triton_attention", "tid": 9, "ts": 60, "dur": 5})
    if replay:
        for row in rows:
            if row.get("cat") == "kernel":
                row["args"] = {"correlation": 8}
        rows.append(
            {
                "ph": "X",
                "cat": "hip_runtime",
                "name": "hipGraphLaunch",
                "tid": 1,
                "ts": 8,
                "dur": 1,
                "args": {"correlation": 8},
            }
        )
        rows = [
            row for row in rows if row.get("cat") != "user_annotation" or row.get("name") == tp.STEP_LABEL
        ]
    if not annotated and not replay:
        rows = [
            row for row in rows if row.get("cat") != "user_annotation" or row.get("name") == tp.STEP_LABEL
        ]
    assert [name for name in components] == ["projections", "mxfp4_experts"]
    return rows


def prefill_events(length=513, *, components=True, outside=True):
    rows = []
    ts = 1.0
    for chunk, size in enumerate(pp.chunks(length)):
        start = ts
        for index, phase in enumerate(pp.PHASES):
            a = start + index * 4
            rows.append(
                {
                    "ph": "X",
                    "cat": "user_annotation",
                    "name": pp.label(chunk, phase),
                    "tid": 7,
                    "ts": a,
                    "dur": 4.0 if phase != "target" else 20.0,
                }
            )
            if components:
                component = "projections"
                rows.append(
                    {
                        "ph": "X",
                        "cat": "user_annotation",
                        "name": tp.component_label(component),
                        "tid": 7,
                        "ts": a + 0.05,
                        "dur": 1.5,
                    }
                )
            corr = 100 * chunk + index
            rows.append(
                {
                    "ph": "X",
                    "cat": "hip_runtime",
                    "name": "launch",
                    "tid": 7,
                    "ts": a + 0.1,
                    "dur": 0.1,
                    "args": {"correlation": corr},
                }
            )
            rows.append(
                {
                    "ph": "X",
                    "cat": "kernel",
                    "name": f"k-{phase}",
                    "tid": 9,
                    "ts": a + 0.3,
                    "dur": 0.5,
                    "args": {"correlation": corr},
                }
            )
        ts = start + 22
    rows.append(
        {
            "ph": "X",
            "cat": "user_annotation",
            "name": tp.PREFILL_STEP_LABEL,
            "tid": 7,
            "ts": 0,
            "dur": ts + 10,
        }
    )
    if outside:
        rows.append(
            {
                "ph": "X",
                "cat": "kernel",
                "name": "outside",
                "tid": 9,
                "ts": ts + 10,
                "dur": 0.5,
                "args": {"correlation": 999},
            }
        )
    return rows


def test_decode_capture_components_mapping_and_gaps():
    summary = tp.analyse_events(decode_events(annotated=True), mode="capture")
    assert summary["diagnostic_only"] is True and summary["excluded_from_timing"] is True
    assert summary["kernel_count"] == 3 and summary["kernel_span_us"] == 55
    assert summary["busy_us"] == 35 and summary["uncovered_us"] == 20
    assert summary["gap_count"] == 2 and summary["max_gap_us"] == 10
    assert summary["gaps"][0] == {"start_us": 20.0, "duration_us": 10.0}
    assert summary["components"]["projections"]["summed_us"] == 20
    assert summary["components"]["mxfp4_experts"]["summed_us"] == 10
    assert summary["components"]["sparse_attention"]["summed_us"] == 5
    assert summary["kernel_mapping"] == {"ordered_mv": "projections", "_expert_four": "mxfp4_experts"}
    assert summary["hardware_counters"] == tp.HARDWARE_COUNTERS
    assert summary["traffic_estimates"]["measured_hardware_counters"] is False


def test_replay_uses_capture_mapping_and_falls_back_to_names():
    capture = tp.analyse_events(decode_events(annotated=True), mode="capture")
    mapping = capture["kernel_mapping"]
    steady = tp.analyse_events(
        decode_events(annotated=False, replay=True, gaps=False), mode="decode", mapping=mapping
    )
    assert steady["components"]["projections"]["launches"] == 1
    assert steady["components"]["mxfp4_experts"]["launches"] == 1
    assert steady["components"]["unattributed"]["launches"] == 0
    fallback = tp.analyse_events(decode_events(annotated=False, replay=False, gaps=False), mode="decode")
    assert fallback["launch_mode"] == "correlated"
    assert fallback["kernel_mapping"] == {}
    validate_summary(fallback, mode="decode")
    summary = dict(steady, trace_sha256="a" * 64, trace_bytes=100)
    tp.validate_summary(summary, mode="decode", require_mapping=True)


def validate_summary(summary, mode):
    tp.validate_summary({**summary, "trace_sha256": "a" * 64, "trace_bytes": 100}, mode=mode)


def test_prefill_chunks_phases_components_and_outside():
    summary = tp.analyse_events(prefill_events(513), mode="prefill", length=513)
    assert summary["chunk_count"] == 2
    assert [chunk["rows"] for chunk in summary["chunks"]] == [512, 1]
    assert summary["phases"]["target"]["launches"] > 0
    assert summary["outside"]["launches"] == 1 and summary["outside"]["busy_us"] == 0.5
    assert sum(value["launches"] for value in summary["components"].values()) == summary["kernel_count"]
    assert summary["components"]["projections"]["launches"] > 0
    summary = {**summary, "trace_sha256": "b" * 64, "trace_bytes": 100}
    tp.validate_summary(summary, mode="prefill")


def test_analyse_rejects_malformed_empty_and_unlabelled_traces():
    with pytest.raises(ValueError, match="event count"):
        tp.analyse_events([], mode="decode")
    with pytest.raises(ValueError, match="Malformed Kineto event"):
        tp.analyse_events(["bad"], mode="decode")
    rows = decode_events(annotated=True)
    rows[2]["dur"] = -1
    with pytest.raises(ValueError, match="Invalid Kineto interval"):
        tp.analyse_events(rows, mode="decode")
    rows = decode_events(annotated=True)
    rows.append(
        {"ph": "X", "cat": "user_annotation", "name": "nano/component/unknown", "tid": 1, "ts": 1, "dur": 1}
    )
    with pytest.raises(ValueError, match="Invalid component span label"):
        tp.analyse_events(rows, mode="decode")
    no_label = [row for row in decode_events(annotated=True) if row.get("name") != tp.STEP_LABEL]
    with pytest.raises(ValueError, match="labelled"):
        tp.analyse_events(no_label, mode="decode")
    no_kernels = [row for row in decode_events(annotated=True) if row.get("cat") != "kernel"]
    with pytest.raises(ValueError, match="device activity"):
        tp.analyse_events(no_kernels, mode="decode")
    with pytest.raises(ValueError, match="target span"):
        tp.analyse_events(
            [row for row in prefill_events(513) if row.get("name") != pp.label(1, "target")],
            mode="prefill",
            length=513,
        )
    with pytest.raises(ValueError, match="Invalid prefill span label"):
        tp.analyse_events(
            [
                *prefill_events(511),
                {
                    "ph": "X",
                    "cat": "user_annotation",
                    "name": "nano/prefill/chunk-x/target",
                    "tid": 1,
                    "ts": 0,
                    "dur": 1,
                },
            ],
            mode="prefill",
            length=511,
        )


def test_summary_from_path_hashes_and_bounds(tmp_path, monkeypatch):
    path = tmp_path / "trace.json"
    path.write_text(json.dumps({"traceEvents": decode_events(annotated=True)}))
    summary = tp.summary_from_path(path, mode="capture")
    assert len(summary["trace_sha256"]) == 64 and summary["trace_bytes"] == path.stat().st_size
    path.write_text("{")
    with pytest.raises(ValueError, match="JSON"):
        tp.summary_from_path(path, mode="capture")
    monkeypatch.setattr(tp, "MAX_TRACE_BYTES", 100)
    path.write_bytes(b"x" * 101)
    with pytest.raises(ValueError, match=r"size 101 outside bound 100"):
        tp.summary_from_path(path, mode="capture")


def test_trace_bounds_are_large_and_report_actual_counts(monkeypatch, tmp_path):
    assert tp.MAX_TRACE_BYTES == 2 * 1024 * 1024 * 1024
    assert tp.MAX_EVENTS == 8_000_000
    assert tp.MAX_KERNELS == 2_000_000
    events = decode_events(annotated=True)
    monkeypatch.setattr(tp, "MAX_EVENTS", len(events) - 1)
    with pytest.raises(ValueError) as exc:
        tp.analyse_events(events, mode="capture")
    assert f"event count {len(events)} > {len(events) - 1}" in str(exc.value)
    monkeypatch.setattr(tp, "MAX_EVENTS", 8_000_000)
    monkeypatch.setattr(tp, "MAX_KERNELS", 1)
    with pytest.raises(ValueError) as exc:
        tp.analyse_events(events, mode="capture")
    assert "Too many Kineto device events 2 > 1" in str(exc.value)
    monkeypatch.setattr(tp, "MAX_KERNELS", 2_000_000)
    path = tmp_path / "small.json"
    path.write_text(json.dumps({"traceEvents": events}))
    size = path.stat().st_size
    monkeypatch.setattr(tp, "MAX_TRACE_BYTES", size - 1)
    with pytest.raises(ValueError) as exc:
        tp.summary_from_path(path, mode="capture")
    assert f"trace size {size} outside bound {size - 1}" in str(exc.value)


def test_validate_summary_rejects_tampering():
    summary = tp.analyse_events(decode_events(annotated=True), mode="capture")
    valid = {**summary, "trace_sha256": "c" * 64, "trace_bytes": 100}
    tp.validate_summary(valid, mode="capture")
    for bad, match in [
        ({**valid, "mode": "prefill"}, "mode"),
        ({**valid, "trace_sha256": "z" * 64}, "trace hash"),
        ({**valid, "trace_bytes": tp.MAX_TRACE_BYTES + 1}, "trace size"),
        ({**valid, "busy_us": valid["summed_us"] + 1}, "union"),
        ({**valid, "components": {}}, "component"),
        ({**valid, "hardware_counters": {"measured": True}}, "counter"),
        ({**valid, "traffic_estimates": {"measured_hardware_counters": True}}, "traffic estimate"),
    ]:
        with pytest.raises(ValueError, match=match):
            tp.validate_summary(bad, mode="capture")
    with pytest.raises(ValueError, match="mapping"):
        tp.validate_summary({**valid, "kernel_mapping": {}}, mode="capture", require_mapping=True)
    with pytest.raises(ValueError, match="reason"):
        tp.validate_summary({"available": False}, mode="capture")
    with pytest.raises(ValueError, match="extra"):
        tp.validate_summary({"available": False, "reason": "x", "busy_us": 1}, mode="capture")


def capture_summary():
    return {
        **tp.analyse_events(decode_events(annotated=True), mode="capture"),
        "trace_sha256": "d" * 64,
        "trace_bytes": 100,
    }


def refresh_component_times(summary, name):
    values = summary["components"][name]
    values["summed_ms"] = values["summed_us"] / 1000.0
    values["busy_ms"] = values["busy_us"] / 1000.0
    values["share_of_host"] = values["summed_us"] / summary["host_step_us"]
    values["share_of_kernel_sum"] = values["summed_us"] / summary["summed_us"]
    values["share_of_busy"] = values["busy_us"] / summary["busy_us"]


@pytest.mark.parametrize(
    "key",
    ["host_step_ms", "busy_ms", "kernel_span_ms", "summed_ms", "overlap_ms", "uncovered_ms"],
)
def test_validate_summary_checks_ms_us_pairs(key):
    summary = capture_summary()
    tp.validate_summary(summary, mode="capture")
    bad = copy.deepcopy(summary)
    bad[key] += 1.0
    with pytest.raises(ValueError, match=f"Inconsistent profile {key}"):
        tp.validate_summary(bad, mode="capture")


def test_validate_summary_checks_gap_and_uncovered_accounting():
    summary = capture_summary()
    tp.validate_summary(summary, mode="capture")
    for key, delta, match in [
        ("gaps_us", 1000.0, "Inconsistent profile gaps_us"),
        ("uncovered_us", 1000.0, "Inconsistent profile uncovered_us"),
        ("max_gap_us", 1.0, "Inconsistent profile gap rows"),
    ]:
        bad = copy.deepcopy(summary)
        bad[key] += delta
        if key == "uncovered_us":
            bad["uncovered_ms"] = bad["uncovered_us"] / 1000.0
        with pytest.raises(ValueError, match=match):
            tp.validate_summary(bad, mode="capture")


def test_validate_summary_checks_component_activity_and_bounds():
    summary = capture_summary()
    tp.validate_summary(summary, mode="capture")
    assert summary["components"]["conv_rms"]["launches"] == 0
    bad = copy.deepcopy(summary)
    bad["components"]["conv_rms"]["busy_us"] = 10 * bad["host_step_us"]
    with pytest.raises(ValueError, match="zero-launch activity"):
        tp.validate_summary(bad, mode="capture")
    bad = copy.deepcopy(summary)
    bad["components"]["conv_rms"]["summed_us"] = 1.0
    with pytest.raises(ValueError, match="zero-launch activity"):
        tp.validate_summary(bad, mode="capture")
    bad = copy.deepcopy(summary)
    bad["components"]["projections"]["busy_us"] += 1.0
    with pytest.raises(ValueError, match="projections busy bounds"):
        tp.validate_summary(bad, mode="capture")
    bad = copy.deepcopy(summary)
    bad["components"]["projections"]["summed_us"] = 40.0
    bad["components"]["projections"]["busy_us"] = bad["busy_us"] + 1.0
    with pytest.raises(ValueError, match="projections global busy bounds"):
        tp.validate_summary(bad, mode="capture")


def test_validate_summary_checks_component_totals_and_shares():
    summary = capture_summary()
    bad = copy.deepcopy(summary)
    bad["components"]["projections"]["summed_us"] += 1.0
    refresh_component_times(bad, "projections")
    with pytest.raises(ValueError, match="Component summed time mismatch"):
        tp.validate_summary(bad, mode="capture")
    bad = copy.deepcopy(summary)
    bad["components"]["projections"]["share_of_host"] += 0.1
    with pytest.raises(ValueError, match="share_of_host"):
        tp.validate_summary(bad, mode="capture")


def test_validate_summary_checks_family_accounting():
    summary = capture_summary()
    bad = copy.deepcopy(summary)
    next(iter(bad["families"].values()))["summed_us"] += 1.0
    with pytest.raises(ValueError, match="Family summed time mismatch"):
        tp.validate_summary(bad, mode="capture")


def test_validate_summary_checks_prefill_phase_accounting():
    summary = tp.analyse_events(prefill_events(513), mode="prefill", length=513)
    summary = {**summary, "trace_sha256": "b" * 64, "trace_bytes": 100}
    tp.validate_summary(summary, mode="prefill")
    bad = copy.deepcopy(summary)
    phase = next(iter(bad["chunks"][0]["phases"].values()))
    phase["busy_ms"] += 1.0
    with pytest.raises(ValueError, match="prefill chunk phase 0/.*ms timing"):
        tp.validate_summary(bad, mode="prefill")
    bad = copy.deepcopy(summary)
    bad["outside"]["launches"] += 1
    with pytest.raises(ValueError, match="prefill launch accounting"):
        tp.validate_summary(bad, mode="prefill")


def test_runtime_weights_and_routing_per_layer():
    # Independently sum model dimensions. All 32 w_decay projections are
    # BF16 matrices. Only the scaled matrices use packed FP8 and E8M0.
    bf16 = 2 * 3072 * (32 * (3072 + 9216 + 4608 + 72 + 24 + 1536 + 1536) + 8 * 132 + 28 * 2 * 768)
    scaled = 3072 * (8 * (4096 + 256 + 256 + 512 + 4096) + 28 * 8192 + 4 * 24576)
    packed = scaled + scaled // 32
    weights = tp._model_weight_breakdown()
    assert weights["projections_weight_per_row"] == bf16 + packed
    # 28 gate matrices and bias vectors, score vectors, IDs and gains.
    per_row = 28 * (2 * 512 * 3072 + 4 * 512 + 4 * 512 + 10 * (4 + 4))
    for stage, rows in (("decode", 1), ("prefill", 17)):
        item = tp.estimate_traffic(stage=stage, prompt_length=17)
        assert item["projection_layout"] == "packed-mxfp8"
        assert item["components"]["routing"] == per_row * rows
        assert item["components"]["projections"] == (bf16 + packed + 4_632_640) * rows


def test_recurrent_traffic_distinguishes_serial_tails_from_fused_chunks():
    def state_transfers(stage, length):
        estimate = tp.estimate_traffic(stage=stage, prompt_length=length)
        rows = 1 if stage == "decode" else length
        other = rows * (12288 * 6 + 18432 * 2)
        return (estimate["components"]["gdp"] / 32 - other) / (24 * 64 * 128 * 4)

    assert state_transfers("decode", 512) == 12
    assert state_transfers("prefill", 16) == 16 * 12
    assert state_transfers("prefill", 17) == 2
    assert state_transfers("prefill", 513) == 2 + 12
    assert state_transfers("prefill", 4088) == 16


def test_traffic_estimates_are_explicit_shape_dtype_estimates():
    decode = tp.estimate_traffic(stage="decode", prompt_length=6)
    assert decode["method"] == "shape-dtype-estimate"
    assert decode["measured_hardware_counters"] is False
    assert set(decode["components"]) == set(tp.COMPONENTS)
    assert decode["components"]["projections"] > 0
    assert decode["components"]["mxfp4_experts"] > 0
    assert decode["components"]["vocabulary_head"] > 0
    assert decode["components"]["gdp"] > 0
    assert decode["components"]["sparse_attention"] > 0
    assert decode["components"]["routing"] > 0
    assert decode["moe_layers"] == 28 and decode["gdp_layers"] == 32 and decode["sparse_layers"] == 8
    long = tp.estimate_traffic(stage="decode", prompt_length=4088, context_length=4089)
    assert long["components"]["sparse_attention"] > decode["components"]["sparse_attention"]
    prefill = tp.estimate_traffic(stage="prefill", prompt_length=4088)
    assert (
        prefill["chunks"] == 8
        and prefill["components"]["mxfp4_experts"] > decode["components"]["mxfp4_experts"]
    )
    with pytest.raises(ValueError, match="stage"):
        tp.estimate_traffic(stage="other", prompt_length=6)
    with pytest.raises(ValueError, match="prompt length"):
        tp.estimate_traffic(stage="decode", prompt_length=0)


def test_rank_components_reports_reduction_potential():
    summary = tp.analyse_events(decode_events(annotated=True), mode="capture")
    ranking = tp.rank_components(summary)
    assert ranking[0]["component"] == "projections"
    assert ranking[0]["saving_25pct_summed_us"] == pytest.approx(5.0)
    assert ranking[0]["saving_25pct_summed_ms"] == pytest.approx(0.005)
    assert ranking[0]["saving_25pct_host_pct"] == pytest.approx(5.0)
    with pytest.raises(ValueError, match="available"):
        tp.rank_components({"available": False})


def conflict_events():
    return [
        {"ph": "X", "cat": "user_annotation", "name": tp.STEP_LABEL, "tid": 1, "ts": 0, "dur": 100},
        {
            "ph": "X",
            "cat": "hip_runtime",
            "name": "launch",
            "tid": 1,
            "ts": 9,
            "dur": 1,
            "args": {"correlation": 1},
        },
        {
            "ph": "X",
            "cat": "hip_runtime",
            "name": "launch",
            "tid": 1,
            "ts": 39,
            "dur": 1,
            "args": {"correlation": 2},
        },
        {
            "ph": "X",
            "cat": "kernel",
            "name": "ordered_mv",
            "tid": 9,
            "ts": 10,
            "dur": 20,
            "args": {"correlation": 1},
        },
        {
            "ph": "X",
            "cat": "kernel",
            "name": "ordered_mv",
            "tid": 9,
            "ts": 40,
            "dur": 10,
            "args": {"correlation": 2},
        },
        {
            "ph": "X",
            "cat": "user_annotation",
            "name": tp.component_label("projections"),
            "tid": 1,
            "ts": 5,
            "dur": 30,
        },
        {
            "ph": "X",
            "cat": "user_annotation",
            "name": tp.component_label("mxfp4_experts"),
            "tid": 1,
            "ts": 35,
            "dur": 20,
        },
    ]


def trace_summary(summary):
    return {**summary, "trace_sha256": "f" * 64, "trace_bytes": 100}


def test_mapping_conflicts_are_explicit_unattributed_not_dropped():
    capture = trace_summary(tp.analyse_events(conflict_events(), mode="capture"))
    assert capture["mapping_conflicts"] == ["ordered_mv"]
    assert capture["kernel_mapping"] == {"ordered_mv": "unattributed"}
    assert capture["components"]["projections"]["launches"] == 1
    assert capture["components"]["mxfp4_experts"]["launches"] == 1
    tp.validate_summary(capture, mode="capture", require_mapping=True)

    replay = [
        {"ph": "X", "cat": "user_annotation", "name": tp.STEP_LABEL, "tid": 1, "ts": 0, "dur": 100},
        {
            "ph": "X",
            "cat": "hip_runtime",
            "name": "hipGraphLaunch",
            "tid": 1,
            "ts": 8,
            "dur": 1,
            "args": {"correlation": 8},
        },
        {
            "ph": "X",
            "cat": "kernel",
            "name": "ordered_mv",
            "tid": 9,
            "ts": 10,
            "dur": 20,
            "args": {"correlation": 8},
        },
    ]
    steady = trace_summary(tp.analyse_events(replay, mode="decode", mapping=capture["kernel_mapping"]))
    assert steady["kernel_mapping"] == capture["kernel_mapping"]
    assert steady["components"]["unattributed"]["launches"] == 1
    assert steady["components"]["unattributed"]["summed_us"] == 20
    assert steady["components"]["projections"]["launches"] == 0
    tp.validate_summary(steady, mode="decode", require_mapping=True)

    bad = copy.deepcopy(capture)
    bad["kernel_mapping"] = {"ordered_mv": "projections"}
    with pytest.raises(ValueError, match="not unattributed"):
        tp.validate_summary(bad, mode="capture", require_mapping=True)
    bad = copy.deepcopy(capture)
    del bad["mapping_conflicts"]
    with pytest.raises(ValueError, match="Missing mapping conflicts"):
        tp.validate_summary(bad, mode="capture", require_mapping=True)
    bad = copy.deepcopy(capture)
    bad["mapping_conflicts"] = ["ordered_mv", "ordered_mv"]
    with pytest.raises(ValueError, match="Invalid mapping conflicts"):
        tp.validate_summary(bad, mode="capture", require_mapping=True)


def test_validate_summary_checks_prefill_geometry_and_budget():
    summary = trace_summary(tp.analyse_events(prefill_events(513), mode="prefill", length=513))
    tp.validate_summary(summary, mode="prefill")
    for mutate, match in [
        (lambda s: s["chunks"][0].__setitem__("rows", 511), "chunk rows"),
        (lambda s: s["expected"]["chunks"].__setitem__(0, 511), "expected geometry"),
        (lambda s: s["chunks"][0]["phases"]["target"].__setitem__("launches", 0), "launch"),
    ]:
        bad = copy.deepcopy(summary)
        mutate(bad)
        with pytest.raises(ValueError, match=match):
            tp.validate_summary(bad, mode="prefill")
    bad = copy.deepcopy(summary)
    bad["budget"] = 256
    with pytest.raises(ValueError, match="expected geometry"):
        tp.validate_summary(bad, mode="prefill")
    bad = copy.deepcopy(summary)
    del bad["expected"]
    with pytest.raises(ValueError, match="expected geometry"):
        tp.validate_summary(bad, mode="prefill")


def test_validate_summary_requires_matching_traffic_limits():
    summary = capture_summary()
    tp.validate_summary(summary, mode="capture")
    for traffic in (
        {"method": "shape-dtype-estimate", "measured_hardware_counters": False},
        {
            "method": "shape-dtype-estimate",
            "measured_hardware_counters": False,
            "limits": "other",
        },
        {"method": "other", "measured_hardware_counters": False, "limits": tp.TRAFFIC_LIMITS},
        {"method": "shape-dtype-estimate", "measured_hardware_counters": True, "limits": tp.TRAFFIC_LIMITS},
    ):
        bad = copy.deepcopy(summary)
        bad["traffic_estimates"] = traffic
        with pytest.raises(ValueError, match="traffic estimate"):
            tp.validate_summary(bad, mode="capture")


def test_decode_profile_budget_clamps_and_requires_context():
    assert tp.decode_profile_budget(4088, 16) == (8, 8)
    assert tp.decode_profile_budget(3968, 16) == (16, 128)
    assert tp.decode_profile_budget(6, 16) == (16, 4090)
    with pytest.raises(ValueError, match="Insufficient decode profile context"):
        tp.decode_profile_budget(4089, 16)
    with pytest.raises(ValueError, match="Insufficient decode profile budget"):
        tp.decode_profile_budget(4088, 4)
    with pytest.raises(ValueError, match="Invalid profile prompt length"):
        tp.decode_profile_budget(0, 16)
    with pytest.raises(ValueError, match="Invalid profile max_tokens"):
        tp.decode_profile_budget(6, True)


def test_validate_graph_capture_checks_steps_and_sums():
    valid = {
        "captures": 2,
        "host_seconds": [0.1, 0.2],
        "total_ms": 300.0,
        "steps": [
            {
                "step": 0,
                "seconds": [0.1, 0.2],
                "replay_delta": 1,
                "body_calls": 1,
                "token_progress": 1,
            }
        ],
    }
    tp.validate_graph_capture(valid)
    cases = [
        ({**valid, "captures": 0}, "count"),
        ({**valid, "captures": 1}, "host seconds"),
        ({**valid, "total_ms": 301.0}, "total"),
        ({**valid, "steps": []}, "steps"),
        (
            {
                **valid,
                "steps": [{**valid["steps"][0], "step": True}],
            },
            "step index",
        ),
        (
            {
                **valid,
                "steps": [{**valid["steps"][0], "seconds": []}],
            },
            "step seconds",
        ),
        (
            {
                **valid,
                "steps": [{**valid["steps"][0], "replay_delta": 0}],
            },
            "replay delta",
        ),
        (
            {
                **valid,
                "steps": [{**valid["steps"][0], "body_calls": -1}],
            },
            "body calls",
        ),
        (
            {
                **valid,
                "steps": [{**valid["steps"][0], "token_progress": -1}],
            },
            "token progress",
        ),
        (
            {
                **valid,
                "steps": [{**valid["steps"][0], "seconds": [0.1]}],
            },
            "step seconds|step sum",
        ),
        (
            {
                **valid,
                "steps": [{**valid["steps"][0], "extra": 1}],
            },
            "fields",
        ),
    ]
    for capture, match in cases:
        with pytest.raises(ValueError, match=match):
            tp.validate_graph_capture(capture)


@pytest.mark.parametrize("shuffle_capture", [True, False])
def test_sequence_uses_device_time_independently_of_export_order(shuffle_capture):
    capture = decode_events(gaps=False)
    replay = decode_events(annotated=False, replay=True, gaps=False)
    shuffled = capture if shuffle_capture else replay
    shuffled.reverse()
    template = tp.analyse_events(capture, mode="capture", emit_sequence=True)["kernel_sequence"]
    assert template == [["ordered_mv", "projections"], ["_expert_four", "mxfp4_experts"]]
    result = tp.analyse_events(replay, mode="decode", sequence=template)
    assert result["sequence_aligned"]
    assert result["components"]["projections"]["busy_us"] == 20
    assert result["components"]["mxfp4_experts"]["busy_us"] == 10


@pytest.mark.parametrize("op", tp.ROCM_BUFFER_OPS)
def test_replay_buffer_operation_can_move_without_reordering_compute(op):
    events = decode_events(gaps=False)
    transfer = dict(events[3], name=op, ts=32, dur=4)
    events.append(transfer)
    capture = tp.analyse_events(events, mode="capture", emit_sequence=True)
    sequence = capture["kernel_sequence"]
    assert capture["buffer_positions"][op] == [1]
    assert sequence[-1] == [op, "other"]
    transfer["ts"] = 60
    replay = tp.analyse_events(events, mode="decode", sequence=sequence)
    assert replay["buffer_positions"][op] == [2]
    assert replay["components"]["other"]["busy_us"] == 4
    assert replay["components"]["mxfp4_experts"]["busy_us"] == 10
    transfer["name"] = next(name for name in tp.ROCM_BUFFER_OPS if name != op)
    with pytest.raises(ValueError, match="Kernel sequence mismatch"):
        tp.analyse_events(events, mode="decode", sequence=sequence)
    transfer["name"] = op
    events[3]["ts"] = 70
    with pytest.raises(ValueError, match="Kernel sequence mismatch"):
        tp.analyse_events(events, mode="decode", sequence=sequence)
    with pytest.raises(ValueError, match="Kernel sequence length mismatch"):
        tp.analyse_events(events[:-1], mode="decode", sequence=sequence)


def test_sequence_alignment_attributes_duplicate_conflicting_kernel_names():
    capture = trace_summary(tp.analyse_events(conflict_events(), mode="capture", emit_sequence=True))
    assert capture["kernel_sequence"] == [
        ["ordered_mv", "projections"],
        ["ordered_mv", "mxfp4_experts"],
    ]
    assert capture["mapping_conflicts"] == ["ordered_mv"]
    assert capture["kernel_mapping"] == {"ordered_mv": "unattributed"}
    tp.validate_summary(capture, mode="capture", require_mapping=True)

    replay_events = [
        {"ph": "X", "cat": "user_annotation", "name": tp.STEP_LABEL, "tid": 1, "ts": 0, "dur": 100},
        {
            "ph": "X",
            "cat": "hip_runtime",
            "name": "hipGraphLaunch",
            "tid": 1,
            "ts": 9,
            "dur": 1,
            "args": {"correlation": 1},
        },
        {
            "ph": "X",
            "cat": "hip_runtime",
            "name": "hipGraphLaunch",
            "tid": 1,
            "ts": 39,
            "dur": 1,
            "args": {"correlation": 2},
        },
        {
            "ph": "X",
            "cat": "kernel",
            "name": "ordered_mv",
            "tid": 9,
            "ts": 10,
            "dur": 20,
            "args": {"correlation": 1},
        },
        {
            "ph": "X",
            "cat": "kernel",
            "name": "ordered_mv",
            "tid": 9,
            "ts": 40,
            "dur": 10,
            "args": {"correlation": 2},
        },
    ]
    steady = trace_summary(
        tp.analyse_events(
            replay_events,
            mode="decode",
            mapping=capture["kernel_mapping"],
            sequence=capture["kernel_sequence"],
        )
    )
    assert steady["sequence_aligned"] is True
    assert steady["mapping_source"] == "capture-sequence"
    assert steady["kernel_mapping"] == capture["kernel_mapping"]
    assert steady["components"]["projections"]["launches"] == 1
    assert steady["components"]["projections"]["summed_us"] == 20
    assert steady["components"]["mxfp4_experts"]["launches"] == 1
    assert steady["components"]["mxfp4_experts"]["summed_us"] == 10
    assert steady["components"]["unattributed"]["launches"] == 0
    tp.validate_summary(steady, mode="decode", require_mapping=True)


def test_sequence_alignment_fails_closed_on_mismatch_and_tamper():
    capture = trace_summary(tp.analyse_events(conflict_events(), mode="capture", emit_sequence=True))
    replay_events = [
        {"ph": "X", "cat": "user_annotation", "name": tp.STEP_LABEL, "tid": 1, "ts": 0, "dur": 100},
        {
            "ph": "X",
            "cat": "hip_runtime",
            "name": "hipGraphLaunch",
            "tid": 1,
            "ts": 9,
            "dur": 1,
            "args": {"correlation": 1},
        },
        {
            "ph": "X",
            "cat": "hip_runtime",
            "name": "hipGraphLaunch",
            "tid": 1,
            "ts": 39,
            "dur": 1,
            "args": {"correlation": 2},
        },
        {
            "ph": "X",
            "cat": "kernel",
            "name": "ordered_mv",
            "tid": 9,
            "ts": 10,
            "dur": 20,
            "args": {"correlation": 1},
        },
        {
            "ph": "X",
            "cat": "kernel",
            "name": "_expert_four",
            "tid": 9,
            "ts": 40,
            "dur": 10,
            "args": {"correlation": 2},
        },
    ]
    with pytest.raises(ValueError, match="Kernel sequence mismatch at index 1"):
        tp.analyse_events(
            replay_events,
            mode="decode",
            mapping=capture["kernel_mapping"],
            sequence=capture["kernel_sequence"],
        )
    with pytest.raises(ValueError, match="Kernel sequence length mismatch"):
        tp.analyse_events(
            replay_events[:4],
            mode="decode",
            mapping=capture["kernel_mapping"],
            sequence=capture["kernel_sequence"],
        )
    with pytest.raises(ValueError, match="Malformed kernel sequence template"):
        tp.analyse_events(
            replay_events[:1] + replay_events[-2:],
            mode="decode",
            mapping=capture["kernel_mapping"],
            sequence=[["ordered_mv", "projections"], ["ordered_mv"]],
        )
    bad = copy.deepcopy(capture)
    bad["sequence_aligned"] = True
    bad["mapping_source"] = "capture"
    with pytest.raises(ValueError, match="Invalid sequence mapping source"):
        tp.validate_summary(bad, mode="capture", require_mapping=True)
    bad = copy.deepcopy(capture)
    bad["kernel_sequence"][0][1] = "other"
    with pytest.raises(ValueError, match="Inconsistent kernel sequence counts"):
        tp.validate_summary(bad, mode="capture", require_mapping=True)


def test_replay_buffer_mix_keeps_measured_durations_and_strict_compute_order():
    copy_op, fill_op = tp.ROCM_BUFFER_OPS
    events = decode_events(gaps=False)
    for start in (31, 35):
        events.append(dict(events[3], name=fill_op, ts=start, dur=3))
    first = tp.analyse_events(events, mode="capture", emit_sequence=True)
    sequence = first["kernel_sequence"]
    for row in events[-2:]:
        row.update(name=copy_op, dur=2)
    replay = tp.analyse_events(events, mode="decode", sequence=sequence)
    assert replay["compute_sequence_sha256"] == first["compute_sequence_sha256"]
    assert first["buffer_summed_us"] == {copy_op: 0, fill_op: 6}
    assert replay["buffer_summed_us"] == {copy_op: 4, fill_op: 0}
    assert replay["components"]["other"]["summed_us"] == 4
    assert replay["components"]["projections"]["busy_us"] == 20
    tp.validate_summary(trace_summary(replay), mode="decode")
    events[3]["name"] = "different_compute"
    with pytest.raises(ValueError, match="Kernel sequence mismatch"):
        tp.analyse_events(events, mode="decode", sequence=sequence)
