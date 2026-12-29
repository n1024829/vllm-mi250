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
            scores=[-0.2, -0.01],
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


def test_free_score_failure_precedes_token_change(monkeypatch):
    monkeypatch.setattr(q, "VOCAB", 16)
    case = dict(id=["heldout", "code", 0], answer="3", teacher=[3] * 32)
    a = dict(
        fixture=digest(case),
        logits=torch.zeros(32, 16),
        tokens=[3, 2],
        scores=[-0.20, -0.01],
        finish="stop",
        correct=True,
    )
    b = dict(a, scores=[-0.31, -0.01])
    report = q.compare(case, a, b)
    assert report["first"] is None and not report["within"]
    assert report["free_max"] == pytest.approx(0.11)
    with pytest.raises(ValueError, match="free scores"):
        q.compare(case, a, dict(b, scores=[float("nan"), -0.01]))
    case["id"][0] = "calibration"
    a["fixture"] = digest(case)
    with pytest.raises(ValueError, match="Unstable"):
        q.compare(case, a, dict(a, logits=a["logits"] + 1))


@pytest.mark.parametrize("corrupt", [False, True])
@pytest.mark.parametrize("chunks", ["whole", "discard", "no_logits"])
def test_capture_checks_real_prefix_and_restores_sampler(monkeypatch, corrupt, chunks):
    monkeypatch.setattr(driver, "VOCAB", 16)
    monkeypatch.setattr(driver.qualification_worker, "sampling", lambda *a, **kw: None)
    case = dict(prompt=[1, 3, 4], teacher=[5] * 32, answer=None)
    resets = []
    original = torch.arange(16, dtype=torch.float32)[None]

    class Model:
        def forward(self, input_ids, positions):
            return input_ids

        def compute_logits(self, hidden_states):
            return original

    target = Model()

    def generate(engine, prompt, tag, params, cap):
        if tag.endswith("-free"):
            assert target.compute_logits(None) is original
            target.forward(torch.tensor(prompt + [3, 2]), positions=torch.arange(len(prompt) + 2))
            return dict(tokens=[3, 2], scores=[-0.3, -0.05], finish="stop")
        pos = 0
        if chunks != "whole":
            for pos in (1, 2):
                inputs = target.forward(torch.tensor([prompt[pos - 1]]), positions=torch.tensor([pos - 1]))
                if chunks == "discard":
                    assert target.compute_logits(inputs) is original
        tokens = []
        for i in range(cap):
            ids = torch.tensor(prompt[pos:] if i == 0 else [tokens[-1]])
            inputs = target.forward(ids, positions=torch.arange(pos, pos + len(ids)))
            pos += len(ids) + int(corrupt and i == 5)
            logits = target.compute_logits(inputs)
            tokens.append(int(logits.argmax()))
        return dict(tokens=tokens, finish="length")

    monkeypatch.setattr(driver.nf, "generate", generate)

    def run():
        return driver.capture(None, target, lambda: resets.append(1), case, "test", None)

    if corrupt:
        with pytest.raises(ValueError, match="Wrong teacher history"):
            run()
    else:
        result = run()
        assert torch.equal(result["logits"], original.expand(32, 16))
        assert len(resets) == 2 and result["terminal_eos"]
    assert target.compute_logits(None) is original


def test_real_dispatch_uses_unbiased_gains_and_identifies_first_layer():
    from vllm_cdna2.models.mistral5_nano.layout import layers

    logits = torch.zeros(3, 512)
    bias = torch.zeros(512)
    bias[12] = 0.125
    ids = torch.tensor([[12, *range(9)]] * 3)
    gains = torch.full((3, 10), 0.1) * 3.16
    mixed = torch.zeros(3, 768, dtype=torch.bfloat16)
    row = q.dispatch(logits, bias, ids, gains, mixed)
    assert row["gap"].tolist() == [0] * 3
    with pytest.raises(ValueError, match="gains"):
        q.dispatch(logits, bias, ids, gains + 0.1, mixed)
    with pytest.raises(ValueError, match="tie order"):
        q.dispatch(logits, bias, ids.roll(1, dims=1), gains, mixed)
    with pytest.raises(ValueError, match="expert capture"):
        q.dispatch(logits, bias, ids, gains, mixed + float("nan"))
    left = {i: row for i, _, moe in layers() if moe}
    assert len(left) == 28
    assert all(v["rows"] == 0 for v in q.route_comparison(left, left, 3).values())
    with pytest.raises(ValueError, match="Missing expert layer"):
        q.route_comparison(left, {}, 3)
    with pytest.raises(ValueError, match="history length"):
        q.route_comparison(left, left, 2)
    right = left.copy()
    for layer, index in [(5, 2), (7, 0), (9, 0)]:
        after = ids.clone()
        after[index] = torch.tensor([12, 9, *range(8)])
        different = logits.clone()
        different[index, 9] = 0.2
        scores = different.sigmoid().gather(-1, after)
        right[layer] = q.dispatch(different, bias, after, scores / scores.sum(-1, keepdim=True) * 3.16, mixed)
    report = q.route_comparison(left, right, 3)
    assert report["ids"] == dict(rows=3, first=(1, 7, 0.0, 0.0))
    assert report["gains"]["rows"] == 3 and report["mixed"]["rows"] == 0


def test_dispatch_audits_teacher_and_free_histories_separately():
    from vllm_cdna2.models.mistral5_nano.layout import layers

    case = dict(prompt=[1, 8])

    def history(n):
        def layer():
            return {
                "ids": torch.zeros(n, 10, dtype=torch.int32),
                "gains": torch.ones(n, 10),
                "mixed": torch.ones(n, 768, dtype=torch.bfloat16),
                "gap": torch.zeros(n),
            }

        return {i: layer() for i, _, moe in layers() if moe}

    def arm(tokens):
        trace = dict(teacher=history(33), free=history(len(tokens) + 1))
        return dict(tokens=tokens, finish="stop", fixture=digest(case), trace=trace)

    a, b = arm([3, 2]), arm([3, 2])
    for r in (a, b):
        r["terminal_eos"] = True
        r["trace"]["free"] = history(4)
    b["trace"]["free"][5]["ids"][-1, 0] = 9
    assert driver.check_dispatch(case, a, b)["free"]["ids"]["first"] == (4, 5, 0.0, 0.0)
    b["terminal_eos"] = False
    with pytest.raises(ValueError, match="Different terminal"):
        driver.check_dispatch(case, a, b)
    b["terminal_eos"] = True
    b["trace"]["free"] = history(5)
    with pytest.raises(ValueError, match="Incomplete expert"):
        driver.check_dispatch(case, a, b)

    a, b = arm([3, 2]), arm([4, 5, 2])
    b["trace"]["free"][5]["ids"][2, 0] = 9
    b["trace"]["teacher"][7]["mixed"][-1, 0] = 0
    report = driver.check_dispatch(case, a, b)
    assert report["free"]["ids"]["rows"] == 0
    assert report["teacher"]["mixed"]["first"] == (33, 7, 0.0, 0.0)
    b["trace"]["free"][5]["ids"][1, 0] = 9
    assert driver.check_dispatch(case, a, b)["free"]["ids"]["first"] == (2, 5, 0.0, 0.0)
    b["trace"]["free"][5]["ids"] = b["trace"]["free"][5]["ids"][:2]
    with pytest.raises(ValueError, match="Incomplete expert"):
        driver.check_dispatch(case, a, b)


def test_complete_eager_review(monkeypatch):
    from copy import deepcopy

    monkeypatch.setattr(q, "VOCAB", 16)
    monkeypatch.setitem(q.SIZES, "heldout", 2)
    cases, records = {}, {}
    for name in q.SLICES:
        for i in range(2):
            case = dict(
                id=["heldout", name, i],
                prompt=[q.SLICES.index(name), i],
                teacher=[3] * 32,
                answer=None if name == "prose" else "3",
            )
            cases[name, i] = case
            arm = dict(
                fixture=digest(case),
                logits=torch.zeros(32, 16),
                tokens=[3, 2],
                scores=[-0.1, -0.01],
                finish="stop",
                correct=True if case["answer"] else None,
            )
            row = q.compare(case, arm, arm)
            row["dispatch"] = {
                history: {field: dict(rows=0, first=None) for field in ("ids", "gains", "mixed")}
                for history in ("teacher", "free")
            }
            records[name, i] = row
    manifest = q.inventory(cases, "heldout")

    def check(data):
        return driver.review_eager(cases, data, expected_inventory=manifest)

    report = check(records)
    assert report["exact_dispatch_and_quality_pass"]
    assert report["slices"]["code"]["reference_perplexity"] == pytest.approx(16)
    assert report["slices"]["code"]["trial_perplexity"] == pytest.approx(16)
    bad = deepcopy(records)
    for i in range(2):
        bad["retrieval", i].update(reference_correct=False, trial_correct=False)
    report = check(bad)
    assert report["slices"]["retrieval"]["shared_errors"] == [0, 1]
    assert not report["distribution_and_generation_pass"]
    bad = deepcopy(records)
    for i in range(2):
        bad["prose", i].update(reference_stop="length", trial_stop="length")
    assert not check(bad)["distribution_and_generation_pass"]
    bad = deepcopy(records)
    bad["code", 0]["dispatch"]["teacher"]["ids"] = dict(rows=1, first=(1, 5, 0.0, 0.0))
    report = check(bad)
    assert report["distribution_and_generation_pass"]
    assert not report["exact_dispatch_and_quality_pass"]
    del bad["code", 0]["dispatch"]["free"]
    with pytest.raises(ValueError, match="Incomplete dispatch"):
        check(bad)
    bad = deepcopy(records)
    bad["code", 0]["overlap"].pop()
    with pytest.raises(ValueError, match="Incomplete teacher"):
        check(bad)
    bad["code", 0] = bad["code", 1]
    with pytest.raises(ValueError, match="Misplaced measurement"):
        check(bad)
    del bad["code", 0]
    with pytest.raises(ValueError, match="Incomplete comparison"):
        check(bad)
    bad = deepcopy(records)
    bad["code", 0]["kl"][0] = 0.05
    with pytest.raises(ValueError, match="Stale prompt decision"):
        check(bad)
