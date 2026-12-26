"""Offline contract for bounded prefill chunk/phase attribution."""

import pytest

from vllm_cdna2.models.mistral5_nano import prefill_profile as pp


@pytest.mark.parametrize(
    "length,chunks,dispatches",
    [
        (511, [511], 40),
        (512, [512], 40),
        (513, [512, 1], 40),
        (2048, [512, 512, 512, 512], 160),
        (2049, [512, 512, 512, 512, 1], 160),
        (3968, [512] * 7 + [384], 320),
        (4088, [512] * 7 + [504], 320),
    ],
)
def test_expected_chunk_counts(length, chunks, dispatches):
    info = pp.expected(length)
    assert info["chunks"] == chunks and info["chunk_count"] == len(chunks)
    assert info["prompt_length"] == length and info["budget"] == 512
    assert info["optimized_chunks"] == sum(size > 16 for size in chunks)
    assert info["gdp_dispatches"] == 32 * info["optimized_chunks"]
    assert info["attention_dispatches"] == 8 * info["optimized_chunks"]
    assert info["prefill_dispatches"] == info["prefill_count"] == dispatches
    assert info["prefill_dispatches"] == 40 * info["optimized_chunks"]
    assert pp.chunks(length) == tuple(chunks)


def test_expected_rejects_invalid_geometry():
    for value in (0, -1, True, "512"):
        with pytest.raises(ValueError):
            pp.chunks(value)
    with pytest.raises(ValueError):
        pp.chunks(10, 0)


def synthetic_events(length, *, missing_chunk=False, only_targets=False):
    events = []
    ts = 1.0
    for chunk, rows in enumerate(pp.chunks(length)):
        if missing_chunk and chunk == 1:
            continue
        start = ts
        phases = ["target"] if only_targets else list(pp.PHASES)
        for index, phase in enumerate(phases):
            a = start + index * 2
            events.append(
                {
                    "ph": "X",
                    "cat": "user_annotation",
                    "name": pp.label(chunk, phase),
                    "tid": 7,
                    "ts": a,
                    "dur": 2.0 if phase != "target" else len(phases) * 2.0,
                }
            )
            corr = 100 * chunk + index
            events.append(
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
            for half in range(1 + (index % 2)):
                events.append(
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "name": f"k-{phase}",
                        "tid": 9,
                        "ts": a + 0.2 + 0.1 * half,
                        "dur": 0.05,
                        "args": {"correlation": corr},
                    }
                )
        ts = start + len(phases) * 2 + 1
    # An outside kernel must not be folded into a chunk/phase.
    events.append(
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
    return events


def test_analyse_attributes_chunks_and_phases():
    result = pp.analyse(synthetic_events(513), 513)
    assert result["diagnostic_only"] is True and result["excluded_from_timing"] is True
    assert result["chunk_count"] == 2
    assert [chunk["rows"] for chunk in result["chunks"]] == [512, 1]
    for chunk in result["chunks"]:
        assert set(chunk["phases"]) == set(pp.PHASES)
        for phase, values in chunk["phases"].items():
            assert values["launches"] > 0 and values["busy_us"] > 0
            assert values["host_us"] > 0 and phase in pp.PHASES
    assert result["outside"]["launches"] == 1 and result["outside"]["busy_us"] == pytest.approx(0.5)
    assert (
        result["kernel_count"]
        == sum(values["launches"] for chunk in result["chunks"] for values in chunk["phases"].values()) + 1
    )
    assert result["host_prefill_us"] > 0 and result["kernel_span_us"] > 0
    assert result["phases"]["target"]["launches"] > 0


def test_analyse_rejects_wrong_chunks_and_labels():
    with pytest.raises(ValueError, match="Expected 2 prefill chunks"):
        pp.analyse(synthetic_events(513, missing_chunk=True), 513)
    with pytest.raises(ValueError, match="Invalid prefill span label"):
        pp.analyse(
            [
                {
                    "ph": "X",
                    "cat": "user_annotation",
                    "name": "nano/prefill/chunk-zero/target",
                    "tid": 1,
                    "ts": 0,
                    "dur": 1,
                }
            ],
            511,
        )
    with pytest.raises(ValueError, match="Expected prefill kernel activity"):
        pp.analyse([], 511)
    with pytest.raises(ValueError, match="target span"):
        events = synthetic_events(511, only_targets=False)
        events = [event for event in events if not (event.get("name") == pp.label(0, "target"))]
        pp.analyse(events, 511)


def test_label_validation():
    assert pp.label(0, "gdp") == "nano/prefill/chunk-0/gdp"
    for chunk, phase in ((-1, "target"), (True, "target"), (0, "other")):
        with pytest.raises(ValueError):
            pp.label(chunk, phase)


def test_analyse_rejects_malformed_events_and_args():
    with pytest.raises(ValueError, match="Malformed Kineto event"):
        pp.analyse(["bad"], 511)
    with pytest.raises(ValueError, match="Malformed Kineto event args"):
        events = synthetic_events(511)
        events[0]["args"] = []
        pp.analyse(events, 511)
    with pytest.raises(ValueError, match="Invalid timestamp"):
        events = synthetic_events(511)
        events[0]["dur"] = -1
        pp.analyse(events, 511)
    with pytest.raises(ValueError, match="Malformed Kineto interval"):
        events = synthetic_events(511)
        events[0].pop("dur")
        pp.analyse(events, 511)
    with pytest.raises(ValueError, match="Malformed Kineto event"):
        events = synthetic_events(511)
        events[0]["name"] = ""
        pp.analyse(events, 511)


def test_prefill_bounds_are_large_and_report_actual_counts(monkeypatch):
    assert pp.MAX_TRACE_BYTES == 2 * 1024 * 1024 * 1024
    assert pp.MAX_EVENTS == 8_000_000
    assert pp.MAX_KERNELS == 2_000_000
    events = synthetic_events(511)
    monkeypatch.setattr(pp, "MAX_EVENTS", len(events) - 1)
    with pytest.raises(ValueError) as exc:
        pp.analyse(events, 511)
    assert f"event count {len(events)} > {len(events) - 1}" in str(exc.value)
    monkeypatch.setattr(pp, "MAX_EVENTS", 8_000_000)
    monkeypatch.setattr(pp, "MAX_KERNELS", 1)
    with pytest.raises(ValueError) as exc:
        pp.analyse(events, 511)
    assert "Too many Kineto device events 2 > 1" in str(exc.value)
