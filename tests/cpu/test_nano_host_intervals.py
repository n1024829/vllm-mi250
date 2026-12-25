import pytest

from vllm_cdna2.models.mistral5_nano.nano_profile import host_intervals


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
