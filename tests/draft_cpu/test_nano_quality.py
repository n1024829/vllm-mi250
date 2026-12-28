"""Small full-distribution controls without a checkpoint or GPU."""

import math

import pytest
import torch

from scripts import nano_quality as driver
from vllm_cdna2.io import digest
from vllm_cdna2.models.mistral5_nano import quality as q


def test_known_good_and_absolute_shift():
    ref = torch.arange(48, dtype=torch.float32).reshape(3, 16)
    row = q.distributions(ref, ref + 12, [0, 1, 2])
    s = q.summary([row])
    assert s["top10"] == 1 and s["mean_kl"] == s["maximum"] == s["perplexity_change"] == 0


def test_direction_and_tails():
    a = torch.zeros(100, 16)
    b = a.clone()
    b[-1, 0] = math.log(15)
    row = q.distributions(a, b, [0] * 100)
    s = q.summary([row])
    assert s["max_kl"] == pytest.approx(math.log(30 / 16) - math.log(15) / 16)
    assert s["p99"] == 0 and s["maximum"] == pytest.approx(math.log(8))
    assert s["perplexity_change"] == pytest.approx(8 ** (-0.01) - 1)


def test_ties_flips_and_invalid():
    a = torch.zeros(3, 16)
    a[:, 0] = torch.tensor([0, 0.049, 0.051])
    b = a.clone()
    b[:, 15] = 0.06
    row = q.distributions(a, b, [0] * 3)
    assert row["near"] == 2 and row["high"] == 1 and row["overlap"] == [9] * 3
    with pytest.raises(ValueError):
        q.distributions(a, b, [0, -1, 0])
    b[-1, -1] = float("nan")
    with pytest.raises(ValueError):
        q.distributions(a, b, [0] * 3)


def test_dispatch():
    s = torch.zeros(1, 512)
    ids = torch.arange(10)[None]
    assert q.route_check(s, ids).item() == 0
    with pytest.raises(ValueError, match="tie order"):
        q.route_check(s, ids.flip(-1))


def test_natural_and_undercoverage():
    a = dict(tokens=[3, 2], finish="stop")
    b = dict(tokens=[3, 4, 2], finish="stop")
    assert q.differences(a, b) == 2
    with pytest.raises(ValueError):
        q.differences(a, dict(tokens=[3], finish="length"))


def test_gates_and_negative_controls(monkeypatch):
    monkeypatch.setattr(q, "VOCAB", 16)
    cases = {}
    for name in q.SLICES:
        for i in range(88):
            cases[name, i] = dict(
                id=["heldout", name, i],
                prompt=[q.SLICES.index(name), i],
                teacher=[3] * 32,
                answer=None if name == "prose" else "3",
            )

    def pair(case):
        a = dict(
            fixture=digest(case),
            logits=torch.zeros(32, 16),
            tokens=[3, 2],
            finish="stop",
            correct=None if case["answer"] is None else True,
        )
        return a, a.copy()

    inventory = q.inventory(cases, "heldout")
    result = q.evaluate(cases, pair, split="heldout", expected_inventory=inventory)
    assert result["distribution_and_generation_pass"]
    assert result["slices"]["code"]["zero_failure_upper"] < 0.05

    def bad(case):
        a, b = pair(case)
        if case["id"] == ["heldout", "retrieval", 87]:
            b["logits"] = a["logits"].clone()
            b["logits"][-1, 4] = 2
        return a, b

    result = q.evaluate(cases, bad, split="heldout", expected_inventory=inventory)
    assert not result["distribution_and_generation_pass"]
    assert result["slices"]["retrieval"]["failures"] == [87]
    assert result["slices"]["retrieval"]["worst_positions"]["kl"][1:] == (87, 32)
    assert result["slices"]["retrieval"]["prompt_standard_errors"]["mean_kl"] > 0
    cases["code", 0]["teacher"] = [4] * 32
    with pytest.raises(ValueError, match="inventory drift"):
        q.evaluate(
            cases, lambda _: pytest.fail("candidate accessed"), split="heldout", expected_inventory=inventory
        )
    cases["code", 0]["prompt"] = cases["prose", 0]["prompt"]
    with pytest.raises(ValueError, match="Repeated"):
        q.evaluate(cases, pair, split="heldout", expected_inventory=inventory)


@pytest.mark.parametrize(
    "text,expected", [(" 42.\nYes", True), ("42.5", False), ("420", False), ("-42", False)]
)
def test_grade(text, expected):
    class Stub:
        def decode(self, ids):
            assert ids == [4]
            return text

    assert driver.grade(Stub(), {"answer": "42"}, [4, 2]) is expected
