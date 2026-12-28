import json

import pytest

from vllm_cdna2.io import digest
from vllm_cdna2.models.mistral5_nano import quality as q


def witness():
    case = dict(answer="4")
    row = dict(
        fixture=digest(case),
        kl=[0.0] * 32,
        overlap=[10] * 32,
        delta_nll=[0.0] * 32,
        reference_nll=[1.0] * 32,
        trial_nll=[1.0] * 32,
        winner_error=[0.0] * 32,
        near=1,
        high=0,
        flips={32: 0.01},
        first=None,
        free_max=0.0,
        reference_stop="stop",
        trial_stop="stop",
        reference_correct=True,
        trial_correct=True,
        within=True,
    )
    return case, row


def test_serialized_flip_margin_keeps_threshold_and_positions():
    case, row = witness()
    q.check_record(case, row)
    restored = json.loads(json.dumps(row))
    q.check_record(case, restored)
    restored.update(near=0, high=1, flips={"32": q.MARGIN}, within=False)
    q.check_record(case, restored)
    assert not q.within_limits(restored)


@pytest.mark.parametrize(
    "change",
    [
        dict(overlap=[11] * 32),
        dict(kl=[-1.0] * 32),
        dict(delta_nll=[False] * 32),
        dict(trial_nll=[1.001] * 32),
        dict(reference_nll=[-1.0] * 32),
        dict(flips={"32": q.MARGIN}),
        dict(flips={"0": 0.01}),
        dict(flips={32: 0.01, "32": 0.01}, near=2),
        dict(near=True),
        dict(reference_stop="unknown", trial_stop="unknown"),
        dict(reference_correct=1),
        dict(first=False),
        dict(free_max=-0.5),
    ],
)
def test_invalid_measurements_cannot_pass_review(change):
    case, row = witness()
    with pytest.raises(ValueError):
        q.check_record(case, row | change)


def test_full_answer_uses_visible_integer_but_compares_every_raw_decision():
    from scripts.nano_quality import grade

    class Tokenizer:
        def decode(self, tokens):
            return "".join({4: "42", 5: "7", 6: " ", 34: "[THINK]", 35: "[/THINK]"}[t] for t in tokens)

    tokenizer = Tokenizer()
    original = dict(answer="42", id=["calibration", "code", 0])
    case = dict(original, protocol=q.ANSWER_PROTOCOL)
    assert not grade(tokenizer, original, [34, 5, 35, 4, 2])
    assert grade(tokenizer, case, [34, 5, 35, 4, 2])
    assert grade(tokenizer, case, [4, 2])
    assert not grade(tokenizer, case, [34, 4, 35, 5, 2])
    assert not grade(tokenizer, case, [34, 4, 35, 4])
    for ids in ([34, 4, 2], [35, 4, 2], [4, 34, 5, 35, 2], [34, 34, 35, 35, 4, 2], [34, 5, 35, 6, 2], [2]):
        with pytest.raises(ValueError):
            grade(tokenizer, case, ids)

    def row(t):
        return dict(tokens=[34] + [5] * 80 + [t, 35, 4, 2], finish="stop")

    assert q.differences(row(4), row(5), cap=q.free_cap(case)) == 82
    with pytest.raises(ValueError):
        q.differences(row(4), row(5))
    assert q.free_cap(original) == 64 and q.free_cap(case) == 1024
    retrieval = dict(case, id=["calibration", "retrieval", 0])
    assert q.free_cap(retrieval) == 512
    with pytest.raises(ValueError):
        q.free_cap(dict(case, protocol="unknown"))


@pytest.mark.parametrize("split,minimum", [("calibration", 3), ("heldout", 55)])
def test_answer_coverage_is_separate_from_paired_agreement(split, minimum):
    cases, rows = {}, {}
    for name in q.SLICES:
        for i in range(q.SIZES[split]):
            case, row = witness()
            case.update(
                id=[split, name, i],
                teacher=[3] * q.STEPS,
                protocol=q.ANSWER_PROTOCOL,
                prompt=[1, q.SLICES.index(name) + 10, i] + [9] * (3581 if name == "retrieval" else 24),
            )
            if name == "prose":
                case["answer"] = None
            correct = None if name == "prose" else i < minimum
            row.update(
                fixture=digest(case), reference_correct=correct, trial_correct=correct, near=0, flips={}
            )
            cases[name, i], rows[name, i] = case, row
    identity = q.inventory(cases, split)

    def review():
        return q.review(cases, rows, split=split, expected_inventory=identity)

    report = review()
    assert all(r["coverage_pass"] for r in report["slices"].values())
    assert report["distribution_and_generation_pass"] is (split == "heldout")
    rows["retrieval", 0].update(
        reference_stop="length", trial_stop="length", reference_correct=False, trial_correct=False
    )
    report = review()
    assert report["slices"]["retrieval"]["within"] and not report["slices"]["retrieval"]["coverage_pass"]
    assert not report["distribution_and_generation_pass"]
    del cases["prose", 0]["protocol"]
    with pytest.raises(ValueError, match="Mixed quality"):
        q.inventory(cases, split)


def test_protocol_selection_keeps_original_prompt_and_caps():
    from scripts.nano_quality import fixture

    class Tokenizer:
        def apply_chat_template(self, messages, *, add_generation_prompt, **kwargs):
            assert add_generation_prompt
            self.options = kwargs
            return [1] + [999] * 25

        def encode(self, text):
            return [1] + [2048 + ord(c) for c in text]

    tok = Tokenizer()
    original = fixture(tok, "calibration", "retrieval", 0)
    assert tok.options == {} and "protocol" not in original and len(original["prompt"]) == 3968
    for name in q.SLICES:
        case = fixture(tok, "calibration", name, 0, answers=True)
        assert tok.options == {"reasoning_effort": "low"}
        assert case["protocol"] == q.ANSWER_PROTOCOL
        assert len(case["prompt"]) + q.free_cap(case) <= 4096
    assert len(case["prompt"]) == 3584 and case["answer"] != original["answer"]
    assert fixture(tok, "calibration", "retrieval", 0) == original


def test_v2_minimum_coverage_is_first_passing_exact_tail():
    import math

    n = q.SIZES["heldout"]
    threshold = q.ANSWER_MINIMUM["heldout"]

    def tail(k):
        return sum(math.comb(n, j) for j in range(k, n + 1)) / 2**n

    assert tail(threshold) <= 0.05 / len(q.SLICES) < tail(threshold - 1)


def test_terminal_forward_is_only_eos_at_next_position():
    from scripts.nano_quality import free_history

    case = dict(prompt=[1, 7, 9], id=["calibration", "code", 0], protocol=q.ANSWER_PROTOCOL)
    free = dict(tokens=[8, 2], finish="stop")
    history = [1, 7, 9, 8]
    assert not free_history(case, free, history, list(range(4)))
    assert free_history(case, free, history + [2], list(range(5)))
    for ids, pos in [
        (history + [2], [0, 1, 2, 3, 3]),
        (history + [2, 2], list(range(6))),
        (history + [3], list(range(5))),
        (history[:-1], list(range(3))),
        ([1, 7, 9, 10, 2], list(range(5))),
    ]:
        with pytest.raises(ValueError, match="Wrong free history"):
            free_history(case, free, ids, pos)
    for row in (dict(tokens=[8, 3], finish="length"), dict(tokens=[8, 3], finish="stop")):
        with pytest.raises(ValueError, match="Wrong free history"):
            free_history(case, row, history + [2], list(range(5)))


def test_revision_draws_keep_control_seeds_and_bind_receipts(monkeypatch):
    from scripts import nano_quality

    class Tokenizer:
        def apply_chat_template(self, messages, *, add_generation_prompt, **kwargs):
            return self.encode(messages[0]["content"])

        def encode(self, text):
            return [1] + [2048 + ord(c) for c in text]

    monkeypatch.setattr(nano_quality.qualification, "check_tokenizer", lambda _: None)
    monkeypatch.setattr(nano_quality, "SIZES", {"calibration": 4})
    tok = Tokenizer()

    def draw(revision=None):
        return nano_quality.fixtures(tok, answers=True, candidate=revision)["calibration"]

    control, left, right = draw(), draw("a" * 40), draw("b" * 40)
    assert all("candidate" not in case for case in control.values())
    assert left == draw("a" * 40)
    assert len({digest(c["prompt"]) for d in (control, left, right) for c in d.values()}) == 48
    assert len({q.inventory(d, "calibration") for d in (control, left, right)}) == 3
    for other in (control, right):
        mixed = left | {("code", 1): other["code", 1]}
        with pytest.raises(ValueError, match="Mixed candidate"):
            q.inventory(mixed, "calibration")
    with pytest.raises(ValueError, match="answer protocol"):
        nano_quality.fixtures(tok, candidate="a" * 40)
    for invalid in ("", "b" * 7, "z" * 40, 4):
        with pytest.raises(ValueError, match="full candidate"):
            draw(invalid)
        with pytest.raises(ValueError, match="full candidate"):
            q.inventory({k: dict(c, candidate=invalid) for k, c in left.items()}, "calibration")


@pytest.mark.parametrize(
    "name,index,length,chunks,serial_tail,eos",
    [
        ("code", 0, 55, 1, 0, True),
        ("retrieval", 1, 3584, 7, 0, True),
        ("prose", 2, 512, 1, 0, False),
        ("prose", 3, 513, 1, 1, True),
        ("reasoning", 4, 528, 1, 16, False),
        ("reasoning", 5, 529, 2, 0, True),
    ],
)
def test_exact_ordered_control_is_stricter_than_an_arithmetic_trial(
    name, index, length, chunks, serial_tail, eos
):
    from copy import deepcopy

    from scripts.nano_quality import check_prefill_control

    case, row = witness()
    case.update(protocol=q.ANSWER_PROTOCOL, prompt=[3] * length, id=["heldout", name, index])
    shared = dict(stream=112 * chunks, w1=56 * chunks, w2=56 * chunks)
    serial = 296 * (31 + 63 + int(eos) + 2 * serial_tail)
    projected = (length - serial_tail) * 448
    unchanged = {key: dict(rows=0, first=None) for key in ("ids", "gains", "mixed")}
    row.update(
        fixture=digest(case),
        near=0,
        flips={},
        exact_logits=True,
        exact_free=True,
        free_count=64,
        terminal_eos=eos,
        order=[16, 1] if index % 2 else [1, 16],
        launches=[
            shared | {"single": serial + 592 * chunks, "ordinary-rows": projected},
            shared | {"single": serial + 144 * chunks, "tile": 448 * chunks, "tiled-rows": projected},
        ],
        dispatch=dict(teacher=unchanged, free=deepcopy(unchanged)),
    )
    check_prefill_control(case, json.loads(json.dumps(row)))
    for change in (
        dict(exact_logits=False),
        dict(exact_free=False),
        dict(free_max=0.01),
        dict(kl=[1e-6] * 32),
        dict(near=1, flips={32: 0.01}),
        dict(order=row["order"][::-1]),
        dict(order=[True if t == 1 else t for t in row["order"]]),
        dict(free_count=q.free_cap(case)),
    ):
        q.check_record(case, row | change)
        with pytest.raises(ValueError):
            check_prefill_control(case, row | change)
    # A missing call or an equal omission in both arms must fail even
    # when the counts still agree and are nonzero.
    for arm, key in ((0, "w1"), (1, "w2"), (1, "stream"), (0, "single"), (1, "single"), (1, "tile")):
        bad = deepcopy(row)
        bad["launches"][arm][key] -= 1
        with pytest.raises(ValueError, match="dispatch"):
            check_prefill_control(case, bad)
        bad["launches"][arm][key] = 0
        with pytest.raises(ValueError, match="dispatch"):
            check_prefill_control(case, bad)
    bad = deepcopy(row)
    bad["launches"][0]["ordinary-rows"] -= 1
    bad["launches"][1]["tiled-rows"] -= 1
    with pytest.raises(ValueError, match="dispatch"):
        check_prefill_control(case, bad)
    with pytest.raises(ValueError, match="dispatch"):
        check_prefill_control(case, row | {"terminal_eos": not eos})
    bad = deepcopy(row)
    bad["launches"][1]["tile"] = True
    with pytest.raises(ValueError, match="dispatch"):
        check_prefill_control(case, bad)
    for phase in ("teacher", "free"):
        bad = deepcopy(row)
        bad["dispatch"][phase]["gains"] = dict(rows=1, first=2)
        with pytest.raises(ValueError, match="trajectories"):
            check_prefill_control(case, bad)
