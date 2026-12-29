"""Check the two Nano 16K replays against frozen decisions before grading extra output."""

import math
import re

from vllm_cdna2.io import digest

ORIGINAL_CAP = 128
CAP = 512
FIELDS = ("tokens", "scores", "top_two")


def _decision(token, score):
    return type(token) is int and 0 <= token < 262144 and type(score) is float and math.isfinite(score)


def _validate(row, cap):
    tokens = row["tokens"]
    n = len(tokens)
    if not 0 < n <= cap or any(len(row[k]) != n for k in FIELDS):
        raise ValueError("Incomplete decision trace")
    if 2 in tokens[:-1] or row["finish"] != ("stop" if tokens[-1] == 2 else "length"):
        raise ValueError("Inconsistent EOS")
    if row["finish"] == "length" and n != cap:
        raise ValueError("Premature truncation")
    for token, score, pair in zip(tokens, row["scores"], row["top_two"], strict=True):
        if (
            not _decision(token, score)
            or len(pair) != 2
            or any(len(p) != 2 or not _decision(*p) for p in pair)
            or pair[0][0] == pair[1][0]
            or (-pair[0][1], pair[0][0]) >= (-pair[1][1], pair[1][0])
            or (token, score) != tuple(pair[0])
        ):
            raise ValueError("Invalid greedy decision")


def _grade(tokenizer, tokens, answer):
    """Report separate raw and visible grades. Only natural EOS can pass."""
    if tokens[-1] != 2:
        return False, False
    specials = [i for i, t in enumerate(tokens) if t < 1000]
    if specials == [len(tokens) - 1]:
        return tokenizer.decode(tokens[:-1], skip_special_tokens=False).strip() == answer, False
    if (
        [tokens[i] for i in specials] != [34, 35, 2]
        or specials[0] != 0
        or not 1 < specials[1] < len(tokens) - 2
    ):
        return False, False
    visible = tokens[specials[1] + 1 : -1]
    return False, tokenizer.decode(visible, skip_special_tokens=False).strip() == answer


def check(name, case, previous, row, tokenizer):
    """Require the original 122-token control or all 128 interrupted decisions."""
    if name not in ("middle", "swap") or not re.fullmatch("[0-9]{6}", case["answer"]):
        raise ValueError("Unexpected register")
    if (
        len(case["prompt"]) != 16256
        or digest(case["prompt"]) != case["sha256"]
        or previous["prompt"] != case["sha256"]
    ):
        raise ValueError("Changed prompt")
    old = previous["row"]
    _validate(old, ORIGINAL_CAP)
    _validate(row, CAP)
    control = name == "swap"
    n = 122 if control else ORIGINAL_CAP
    if len(old["tokens"]) != n or old["finish"] != ("stop" if control else "length"):
        raise ValueError("Unexpected original stop")
    if digest([old[k] for k in FIELDS]) != digest([row[k][:n] for k in FIELDS]):
        raise ValueError("Changed prefix")
    prefix = row["tokens"][:n]
    if not control and (prefix[0] != 34 or min(prefix[1:]) < 1000):
        raise ValueError("Expected unfinished reasoning")
    raw, visible = _grade(tokenizer, prefix, case["answer"])
    if raw or visible != control or previous["raw"] is not raw or previous["visible"] is not visible:
        raise ValueError("Changed original grade")
    return _grade(tokenizer, row["tokens"], case["answer"])
