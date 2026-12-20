"""No model or network needed. Exercise the diagnostic and original validator together."""

import json
from pathlib import Path

import pytest

from tests.helpers.inkling_api_contract import tool_choice
from tests.helpers.mini_cases import ANSWERS, ARMS, candidate, difference, fixtures
from vllm_cdna2 import serve
from vllm_cdna2.io import digest, read
from vllm_cdna2.models.inkling2_mini.mini_frames import (
    CALL,
    END,
    EOS,
    HELIUM_NAME,
    MODEL,
    TEXT,
    THINK,
    summary,
)

FN = "get_helium_symbol"
NAME = list(HELIUM_NAME)
SYMBOLS = {
    MODEL: "message_model",
    THINK: "content_thinking",
    END: "end_message",
    CALL: "content_invoke_tool_json",
    TEXT: "content_text",
    EOS: "content_model_end_sampling",
    200000: "message_user",
}
PAYLOAD = {1: "{}", 2: json.dumps({"name": FN, "args": {}}), 3: "wrong", 4: "x"}


class Tokens:
    eos_token_id = EOS

    def convert_ids_to_tokens(self, ids):
        return [f"<|{SYMBOLS[i]}|>" if i in SYMBOLS else "payload" for i in ids]

    def decode(self, ids, skip_special_tokens=False):
        return FN if ids == NAME else "".join(PAYLOAD.get(i, "?") for i in ids)


def response(ids, finish="stop", calls=False, content="{}"):
    message = dict(content=content)
    if calls:
        message["tool_calls"] = [dict(type="function", function=dict(name=FN, arguments="{}"))]
    return dict(model=serve.MODEL, choices=[dict(token_ids=ids, message=message, finish_reason=finish)])


@pytest.mark.parametrize("spans", [0, 1, 2])
def test_visible(spans):
    ids = [MODEL, THINK, 4, END] * spans + [MODEL, TEXT, 1, END, EOS]
    raw = response(ids)
    assert tool_choice(raw, Tokens(), "none")["finish"] == "stop"
    info = summary(raw)
    assert info["reasoning_count"] == info["thinking_blocks"] == spans
    assert info["first_text"] == 4 * spans + 1
    assert info["state"] == "ended" and not info["malformed"]


@pytest.mark.parametrize(
    "tail,state",
    [
        ([MODEL, THINK, 4], "thinking"),
        ([MODEL, TEXT, 1], "text"),
        ([MODEL, TEXT, 1, END], "between"),
        ([MODEL, TEXT, 1, END, EOS], "ended"),
    ],
)
def test_cutoff(tail, state):
    ids = [MODEL, THINK] + [4] * (249 - len(tail)) + [END, MODEL, THINK, 4, END] + tail
    assert len(ids) == 256
    raw = response(ids, "length")
    assert summary(raw)["state"] == state
    with pytest.raises(AssertionError):
        tool_choice(raw, Tokens(), "none")
    raw["choices"][0]["finish_reason"] = "stop"
    if ids[-1] == EOS:
        assert tool_choice(raw, Tokens(), "none")["count"] == 0
    else:
        with pytest.raises(AssertionError):
            tool_choice(raw, Tokens(), "none")


@pytest.mark.parametrize("mode", ["auto", "required", "named"])
@pytest.mark.parametrize("header", [NAME, []])
def test_explicit_or_anonymous(mode, header):
    ids = [MODEL, THINK, 4, END, MODEL, *header, CALL, 2, END, EOS]
    raw = response(ids, "stop" if mode == "named" else "tool_calls", True, "")
    s = summary(raw)
    assert not s["malformed"] and s["raw_calls"] == s["parsed_calls"] == 1
    assert s["generated_sha256"] == digest(ids)
    assert tool_choice(raw, Tokens(), mode)["name"] == FN
    with pytest.raises(AssertionError):
        tool_choice(raw, Tokens(), "none")
    raw["choices"][0]["message"]["tool_calls"][0]["function"]["name"] = "wrong"
    with pytest.raises(AssertionError):
        tool_choice(raw, Tokens(), mode)


@pytest.mark.parametrize(
    "middle",
    [
        [3, CALL, 2],
        [*NAME[:-1], CALL, 2],
        [*NAME, TEXT, 1],
        [*NAME, 3, CALL, 2],
        [THINK, 200000, END, MODEL, CALL, 2],
        [TEXT, 4, CALL, 2],
        [CALL, 2, EOS],
        [CALL, 2, MODEL, CALL, 2],
    ],
)
def test_malformed(middle):
    raw = response([MODEL, *middle, END, EOS], calls=True, content="")
    assert summary(raw)["malformed"]
    with pytest.raises(AssertionError):
        tool_choice(raw, Tokens(), "named")


def test_reserved_payload():
    assert summary(response([MODEL, TEXT, 199998, END, EOS]))["malformed"]


def test_raw_disagreements():
    for content, calls in [("other", False), ("{}", True)]:
        with pytest.raises(AssertionError):
            tool_choice(response([MODEL, TEXT, 1, END, EOS], content=content, calls=calls), Tokens(), "none")
    raw = response([MODEL, THINK, *([4] * 126)], "length", content="")
    assert summary(raw)["reasoning_count"] == 126 and not summary(raw)["eos"]
    with pytest.raises(AssertionError):
        tool_choice(raw, Tokens(), "none")


def test_immutable_requests_and_independent_arms():
    locks = read(Path(__file__).parents[1] / "helpers/mini_locks.json")
    archive = fixtures()
    assert len(archive) == 26 and len(locks) == 30
    for key, body in archive.items():
        lock = locks[key + "/original"]
        assert digest(body) == lock["request"]
        assert body["max_tokens"] == lock["budget"] == (128 if key.startswith("tool/") else 256)
        assert lock["state"] == "between"
        if key in ANSWERS:
            for arm in ARMS:
                alt = candidate(body, arm)
                assert digest(alt) == locks[key + "/" + arm]["request"]
                assert alt["max_tokens"] == body["max_tokens"]
                assert digest(body) == lock["request"]
    assert difference([4, MODEL, TEXT], [1, MODEL, THINK])["structural"]["index"] == 2
    assert difference([MODEL], [MODEL, THINK])["first"]["left"] == "exhausted"
