"""Synthetic Nano register trajectories. Never load a model or private inputs."""

import pytest

from scripts import nano_continuation as study
from vllm_cdna2.io import digest


class Tokenizer:
    def decode(self, tokens, *, skip_special_tokens):
        assert not skip_special_tokens
        return "".join({1000: "work", 1001: "123456", 1002: "123457"}[t] for t in tokens)


def row(tokens):
    return dict(
        tokens=tokens,
        scores=[-0.1] * len(tokens),
        top_two=[[(t, -0.1), (2000, -0.4)] for t in tokens],
        finish="stop" if tokens[-1] == 2 else "length",
    )


def replay(control=False, tail=(35, 1001, 2)):
    prompt = [1] + [1000] * 16255
    case = dict(answer="123456", prompt=prompt, sha256=digest(prompt))
    tokens = [34] + [1000] * (118 if control else 127)
    if control:
        tokens += [35, 1001, 2]
    old = dict(prompt=case["sha256"], row=row(tokens), raw=False, visible=control)
    current = row(tokens if control else tokens + list(tail))
    return ["swap" if control else "middle", case, old, current, Tokenizer()]


@pytest.mark.parametrize("control", [False, True])
def test_exact_replay(control):
    assert study.check(*replay(control)) == (False, True)


@pytest.mark.parametrize(
    "tail",
    [[35, 1002, 2], [35, 1001, 1002, 2], [34, 35, 1001, 2], [35, 35, 1001, 2], [35, 2], [2], [1000] * 384],
)
def test_failed_answers_remain_failures(tail):
    assert study.check(*replay(tail=tail)) == (False, False)


@pytest.mark.parametrize(
    "change",
    [
        "prompt",
        "manifest",
        "selected",
        "runner",
        "score",
        "stop",
        "grade",
        "missing",
        "nan",
        "bool",
        "duplicate",
        "order",
        "eos",
    ],
)
def test_corrupt_evidence(change):
    args = replay()
    _, case, old, new, _ = args
    if change == "prompt":
        case["prompt"][1] += 1
    elif change == "manifest":
        old["prompt"] = "0" * 64
    elif change == "selected":
        new["tokens"][127] = 1002
        new["top_two"][127][0] = (1002, -0.1)
    elif change == "runner":
        new["top_two"][127][1] = (2000, -0.4000001)
    elif change == "score":
        new["scores"][127] = -0.100001
        new["top_two"][127][0] = (1000, -0.100001)
    elif change == "stop":
        old["row"]["finish"] = "stop"
    elif change == "grade":
        old["visible"] = True
    elif change == "missing":
        new["scores"].pop()
    elif change == "nan":
        new["top_two"][-1][1] = (1000, float("nan"))
    elif change == "bool":
        new["tokens"][-1] = True
    elif change == "duplicate":
        new["top_two"][-1][1] = (2, -0.4)
    elif change == "order":
        new["top_two"][-1].reverse()
    else:
        new["tokens"][128] = 2
    with pytest.raises(ValueError):
        study.check(*args)


@pytest.mark.parametrize("tail", [[35, 1001], [1000] * 382 + [35, 1001, 2]])
def test_invalid_cap(tail):
    with pytest.raises(ValueError):
        study.check(*replay(tail=tail))


def test_preserve_first_128_even_when_512th_is_eos():
    assert study.check(*replay(tail=[1000] * 381 + [35, 1001, 2])) == (False, True)


def test_control_cannot_extend():
    args = replay(control=True)
    args[3] = row([34] + [1000] * 119 + [35, 1001, 2])
    with pytest.raises(ValueError, match="prefix"):
        study.check(*args)
