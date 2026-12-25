from contextlib import contextmanager

import pytest

from vllm_cdna2.models.mistral5_nano.nano_profile import _decode_window, host_intervals


@pytest.mark.parametrize("runtime", [False, True])
def test_collection_barrier_scope(runtime):
    scope, calls = [], []

    @contextmanager
    def record(label):
        scope.append(label)
        yield
        scope.pop()

    with _decode_window(record, lambda: calls.append(tuple(scope)), runtime=runtime):
        assert scope == ["nano/decode"]
    assert calls == [("nano/profiler_drain" if runtime else "nano/decode",)]


def test_overlapping_launches_and_waits_are_not_additive():
    def event(name, start, end, cat="user_annotation"):
        return dict(name=name, ts=start, dur=end - start, cat=cat, ph="X")

    events = [
        event("nano/decode", 10, 50),
        event("nano/schedule", 8, 15),
        event("nano/replay", 14, 23),
        event("K", 20, 38, "kernel"),
        event("copy", 35, 42, "gpu_memcpy"),
        event("hipStreamSynchronize", 34, 45, "hip_runtime"),
        event("nano/output_wait", 33, 55),
    ]
    result = host_intervals(events)
    assert result["device_us"] == 22
    assert result["host_union_us"] == 30
    assert result["exposed_host_us"] == 18
    assert result["inclusive_us"]["schedule"] == 5
    with pytest.raises(ValueError):
        host_intervals(events[1:])


def test_profiler_drain_is_outside_engine_step():
    events = [
        dict(name="nano/decode", ts=10, dur=20, cat="user_annotation", ph="X"),
        dict(name="hipStreamSynchronize", ts=12, dur=5, cat="hip_runtime", ph="X"),
        dict(name="kernel", ts=15, dur=24, cat="kernel", ph="X"),
        dict(name="nano/profiler_drain", ts=30, dur=12, cat="user_annotation", ph="X"),
        dict(name="hipDeviceSynchronize", ts=31, dur=10, cat="hip_runtime", ph="X"),
    ]
    result = host_intervals(events)
    assert result["step_us"] == 20
    assert result["device_us"] == 15
    assert result["uncovered_us"] == 5
    assert result["inclusive_us"]["sync"] == 5
    assert result["exposed_host_us"] == 3
