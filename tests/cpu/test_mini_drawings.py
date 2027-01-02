"""Drawing scorer contracts run without the optional PDF rendering environment."""

import json
from collections import Counter

import pytest

from scripts import mini_drawings as drawings


def test_identical_questions_and_complete_crop_coverage():
    for sheet in drawings.SHEETS:
        whole = drawings.key(sheet)
        assert set(whole) == set("1234")
        assert {v["feature"] for v in whole.values()} == set("ABCD")
        crops = [drawings.key(sheet, view) for view in drawings.REGIONS if view != "page"]
        assert sum(map(len, crops)) == len(whole)
        assert {k: v for crop in crops for k, v in crop.items()} == whole
        counts = drawings.score(whole, json.dumps(whole))
        report = drawings.summarize(counts)
        assert report["pass"] and report["exact"]["count"] == 4
        assert report["exact"]["wilson95"][0] < 1
        assert report["false_confident"]["count"] == 0


@pytest.mark.parametrize(
    ("label", "field", "value", "metric"),
    [
        ("1", "value", "⌀1.250", "value_and_unit"),
        ("1", "value", "12.50", "value_and_unit"),
        ("1", "value", "⌀12.5", "value_and_unit"),
        ("2", "unit", "cm", "value_and_unit"),
        ("3", "value", "−0.80", "value_and_unit"),
        ("4", "value", "0.08", "value_and_unit"),
        ("2", "tolerance", "+0.01", "tolerance"),
        ("3", "tolerance", "±0.50", "tolerance"),
        ("1", "feature", "B", "feature"),
    ],
)
def test_one_wrong_field(label, field, value, metric):
    expected = drawings.key(drawings.SHEETS[0])
    answers = {k: dict(v) for k, v in expected.items()}
    answers[label][field] = value
    counts = drawings.score(expected, json.dumps(answers))
    assert counts["false_confident"] == 1 and counts["exact"] == 3
    for name in ("value_and_unit", "feature", "tolerance"):
        assert counts[name] == 4 - (name == metric)
    assert not drawings.summarize(counts)["pass"]


def test_crossed_leaders_and_mixed_failures():
    expected = drawings.key(drawings.SHEETS[0])
    swapped = dict(expected)
    swapped["1"], swapped["2"] = expected["2"], expected["1"]
    counts = drawings.score(expected, json.dumps(swapped))
    assert counts["feature"] == 2 and counts["false_confident"] == 2
    mixed = {"1": None, "2": dict(expected["2"], value=1.25), "4": dict(expected["4"], value="-0.08")}
    counts = drawings.score(expected, json.dumps(mixed))
    assert counts["abstained"] == counts["invalid"] == counts["omitted"] == counts["exact"] == 1
    assert counts["false_confident"] == 0


@pytest.mark.parametrize("response", ['{"1":null,"1":null}', '{"5":null}', "[]", "not json"])
def test_ungradable_sheet(response):
    counts = drawings.score(drawings.key(drawings.SHEETS[0]), response)
    assert counts == Counter(total=4, invalid=4)
    assert not drawings.summarize(counts)["pass"]


def test_no_empty_pass():
    with pytest.raises(ValueError):
        drawings.summarize(Counter())


def test_device_request_omits_keys_and_checks_image_accounting(tmp_path, monkeypatch):
    from scripts import mini_drawing_benchmark as benchmark

    row = dict(
        case="h1-vector-left-640",
        question="Read callout 4",
        image="AAAA",
        visual_tokens=2,
        answers=drawings.key(drawings.SHEETS[1], "left"),
        png_sha256="fixture",
    )
    answer = json.dumps(row["answers"])
    choice = dict(finish_reason="stop", message=dict(content=answer))
    result = dict(
        prompt_token_ids=[200005, 200054, 200054, 200010], usage=dict(prompt_tokens=4), choices=[choice]
    )

    def respond(path, body, timeout):
        assert path == "/v1/chat/completions" and timeout == 180
        assert "answers" not in body and "−0.70" not in json.dumps(body, ensure_ascii=False)
        assert body["temperature"] == 0 and body["return_token_ids"]
        return result

    monkeypatch.setattr(benchmark.serve, "call", respond)
    monkeypatch.setattr(benchmark.telemetry, "snapshot", lambda: {"hbm_devices": [{"used_bytes": 4096}]})
    report = benchmark.measure([row], tmp_path / "sample.jsonl")
    assert report["vector-crops"]["pass"]
    choice["finish_reason"] = "length"
    assert benchmark.grade(row, result)["invalid"] == 1
    result["prompt_token_ids"] = [200005, 200054, 200010, 200054]
    with pytest.raises(ValueError, match="positions"):
        benchmark.grade(row, result)
    result["prompt_token_ids"] = [200005, 200054, 200010]
    with pytest.raises(ValueError, match="accounting"):
        benchmark.grade(row, result)


def test_incomplete_or_unpinned_inputs(tmp_path, monkeypatch):
    from scripts import mini_drawing_benchmark as benchmark

    (tmp_path / "manifest.json").write_bytes(b"[]")
    with pytest.raises(ValueError, match="manifest"):
        benchmark.inventory(tmp_path)
    monkeypatch.setattr(benchmark, "HELD_OUT_SHA256", drawings.digest(b"[]"))
    with pytest.raises(ValueError, match="complete"):
        benchmark.inventory(tmp_path)
