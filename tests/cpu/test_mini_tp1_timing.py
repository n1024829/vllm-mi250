"""Accounting and control checks for the single-client timing probe."""

import pytest

from scripts import mini_tp1_timing as timing


@pytest.mark.parametrize("arm", ["native", "q8"])
def test_dispatch_counts(arm):
    before = dict(native=3, q8=5)
    after = dict(before, codes=[["reader", "merge"]] if arm == "q8" else [])
    after[arm] += 504
    timing.validate_count(arm, before, after)
    for wrong in (
        dict(after, native=after["native"] + 1),
        dict(after, q8=after["q8"] - 1),
        dict(after, codes=[] if arm == "q8" else [["reader", "merge"]]),
    ):
        with pytest.raises(ValueError):
            timing.validate_count(arm, before, wrong)


def test_metrics_and_bad_stream():
    stream = dict(
        status="pass",
        finish_reason="length",
        output_tokens=64,
        token_events=64,
        first_event_tokens=1,
        start=1.0,
        first=1.25,
        last=3.25,
        end=3.5,
        ttft_s=0.25,
        prompt_token_ids=[55],
        output_token_ids=[42] * 64,
    )
    item = timing.measure(stream)
    assert item["ttft_ms"] == 250
    assert item["decode_tps"] == 31.5
    assert item["total_tps"] == 25.6
    assert "output_token_ids" not in item
    for changes in (
        dict(status="failed"),
        dict(finish_reason="stop"),
        dict(token_events=63),
        dict(last=1.25),
        dict(ttft_s=float("nan")),
        dict(end=3.0),
    ):
        with pytest.raises(ValueError):
            timing.measure(dict(stream, **changes))


def test_summary_coverage():
    results = [
        dict(rep=rep, length=length, ttft_ms=rep, decode_tps=rep, total_tps=rep)
        for rep in [3, 1, 2]
        for length in (256, 2048, 3968)
    ]
    assert timing.summarize(results)["3968"]["decode_tps"] == [1, 2, 3]
    for wrong in (results[:-1], results + results[:1], [*results[:-1], results[2]]):
        with pytest.raises(ValueError):
            timing.summarize(wrong)
