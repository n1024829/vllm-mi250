from unittest.mock import Mock, patch

import pytest

from scripts import nano_gsm8k as g
from vllm_cdna2.io import digest


@pytest.mark.parametrize(
    ("text", "expected"), [("1 then 2,345", 2345), ("-12.5", 5), ("none", None), ("00", 0), ("012", None)]
)
def test_upstream_extractor(text, expected):
    assert g.extract(text) == expected


def test_dataset_lock(tmp_path):
    (tmp_path / "train.jsonl").write_text("{}")
    with pytest.raises(ValueError, match="Changed dataset"):
        list(g.questions(tmp_path))


def test_template_and_budget():
    tokenizer = Mock()
    ids = g.HIGH + [1100] * (g.CONTEXT - g.CAP - len(g.HIGH) - 1) + [4]
    tokenizer.apply_chat_template.return_value = ids
    assert g.render(tokenizer, "Q") == ids
    tokenizer.apply_chat_template.assert_called_once_with(
        [{"role": "user", "content": "Q"}], add_generation_prompt=True, reasoning_effort="high"
    )
    tokenizer.apply_chat_template.return_value = [1, 3, 1024, 4]
    with pytest.raises(ValueError, match="effort"):
        g.render(tokenizer, "Q")
    tokenizer.apply_chat_template.return_value = ids[:-1] + [1100, 4]
    with pytest.raises(ValueError, match="budget"):
        g.render(tokenizer, "Q")


class Digits:
    def decode(self, tokens, *, skip_special_tokens):
        assert not skip_special_tokens
        return "".join(str(t - 1000) for t in tokens)


@pytest.mark.parametrize(
    "tokens", [[2], [34, 1003, 2], [34, 35, 1003, 2], [1003, 35, 2], [34, 1003, 35, 2], [1, 1003, 2]]
)
def test_invalid_answers(tokens):
    assert g.answers(Digits(), tokens, "stop") == (None, None)


@pytest.mark.parametrize(
    ("tokens", "finish"),
    [
        ([2, 1004, 2], "stop"),
        ([1005], "length"),
        ([1005], "stop"),
        ([1005, 2], "length"),
        ([False, 2], "stop"),
        ([262144, 2], "stop"),
        ([1004] * g.CAP + [2], "stop"),
        ([], "stop"),
    ],
)
def test_broken_receipts(tokens, finish):
    with pytest.raises(ValueError):
        g.validate(tokens, finish)


def batch(rows):
    return dict(
        protocol=g.protocol(),
        job="1",
        checkpoint=g.CHECKPOINT,
        peak_bytes=1,
        controls=[0, 0.10],
        rows=rows,
        rows_sha256=digest(rows),
    )


def record(i, tokens):
    return dict(
        index=i, prompt=digest([1, 1000 + i]), tokens=tokens, finish="stop" if tokens[-1] == 2 else "length"
    )


def test_full_denominator_includes_failures():
    cases = [([1, 1000 + i], 3) for i in range(g.COUNT)]
    rows = [record(i, [1003, 2]) for i in range(g.COUNT)]
    rows[:5] = [
        record(0, [1009, 2]),
        record(1, [34, 1003, 35, 1009, 2]),
        record(2, [34, 1008, 35, 1003, 2]),
        record(3, [1003] * g.CAP),
        record(4, [2]),
    ]
    report = g.summarize(Digits(), cases, [batch(rows[5:]), batch(rows[:5])])
    assert report["total"] == 1319 and report["truncated"] == 1 and report["natural"] == 1318
    assert report["raw"]["correct"] == 1314 and report["raw"]["invalid"] == 3
    assert report["visible"]["correct"] == 1315 and report["visible"]["invalid"] == 1
    assert report["visible"]["accuracy"] == 1315 / 1319
    assert g.interval(50, 100) == pytest.approx((0.40383153, 0.59616847))


def test_incomplete_or_mixed_runs():
    cases = [([1, 1000], 3)]
    good = batch([record(0, [1003, 2])])
    with patch.object(g, "COUNT", 1):
        for batches in (
            [],
            [good, good],
            [batch([record(1, [1003, 2])])],
            [batch([dict(record(0, [1003, 2]), prompt="other")])],
            [dict(good, controls=[0, 0.1001])],
            [dict(good, checkpoint="other")],
            [dict(good, rows_sha256="changed")],
            [dict(good, protocol={})],
        ):
            with pytest.raises(ValueError):
                g.summarize(Digits(), cases, batches)


def test_verify_range_without_grading():
    cases = [([1, 1000 + i], 3) for i in range(g.COUNT)]
    rows = [record(2, [1003, 2]), record(3, [1003] * g.CAP)]
    receipt = batch(rows)
    with patch.object(g, "answers", side_effect=AssertionError("Unexpected grading")):
        result = g.verify_range(cases, receipt, 2, 4, "1")
    assert result == dict(start=2, end=4, job="1", rows_sha256=digest(rows))
    with pytest.raises(ValueError, match="Incomplete coverage"):
        g.summarize(Digits(), cases, [receipt])
    for start, end, job in [(0, 2, "1"), (2, 4, "9"), (2, 5, "1"), (-1, 1, "1"), (2, 2, "1")]:
        with pytest.raises(ValueError):
            g.verify_range(cases, receipt, start, end, job)


@pytest.mark.parametrize(
    "change",
    [
        lambda a, b: batch([a, a]),
        lambda a, b: batch([b, a]),
        lambda a, b: batch([dict(a, index=False), b]),
        lambda a, b: batch([dict(a, prompt="wrong"), b]),
        lambda a, b: batch([dict(a, finish="length"), b]),
        lambda a, b: batch([dict(a, tokens=[2, 2]), b]),
        lambda a, b: dict(batch([a, b]), controls=[0, 0.101]),
        lambda a, b: dict(batch([a, b]), rows_sha256="changed"),
        lambda a, b: dict(batch([a, b]), protocol={}),
        lambda a, b: dict(batch([a, b]), job="0"),
    ],
)
def test_bad_control_receipt(change):
    cases = [([1, 1000 + i], 3) for i in range(g.COUNT)]
    receipt = change(record(0, [1003, 2]), record(1, [1003, 2]))
    with pytest.raises(ValueError):
        g.verify_range(cases, receipt, 0, 2, receipt["job"])
