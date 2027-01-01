import json
from types import SimpleNamespace

import pytest

from scripts import nano_chat as chat


@pytest.mark.parametrize("effort", (None, "low", "high", "max"))
@pytest.mark.parametrize("case", chat.CHOICES)
def test_fixture(effort, case):
    body = chat.payload(effort, case, True)
    assert ("reasoning_effort" in body) == (effort is not None)
    assert body.get("reasoning_effort") == effort
    assert body.pop("stream") is True
    assert body == {k: v for k, v in chat.payload(effort, case, False).items() if k != "stream"}
    assert (body["temperature"], body["seed"], body["max_completion_tokens"]) == (0, 121818, 512)
    if case == "absent":
        assert "tools" not in body and "tool_choice" not in body
        return
    tools = body["tools"]
    assert [t["function"]["name"] for t in tools] == ["weigh_bin", "lookup_bin"]
    assert all(t["function"]["strict"] for t in tools)
    if case == "named":
        assert body["tool_choice"] == dict(type="function", function=dict(name="lookup_bin"))
    else:
        assert body["tool_choice"] == (case if case in ("none", "required") else "auto")
    if case == "result":
        _, assistant, result = body["messages"]
        (call,) = assistant["tool_calls"]
        assert call["id"] == result["tool_call_id"] == "nano00001"
        assert json.loads(call["function"]["arguments"]) == {"bin": "A7"}
        assert json.loads(result["content"]) == {"color": "blue"}


@pytest.mark.parametrize("value", [None, "", "bad", "junknano00001", "nano00002"])
def test_check_result_before_mistral_truncation(value):
    messages = chat.payload(None, "result", False)["messages"]
    result = messages[-1]
    if value is None:
        del result["tool_call_id"]
    else:
        result["tool_call_id"] = value
    with pytest.raises(ValueError, match="result ID"):
        chat.check_result(messages)


def test_effective_effort():
    tok = SimpleNamespace(decode=lambda ids: '{"reasoning_effort": "high"}')
    ids = [1, 36, 1000, 37, 3, 2000, 4]
    chat.check_frame(tok, ids, None, "absent")
    for effort in ("low", "max", "medium", ""):
        with pytest.raises(ValueError, match="effective effort"):
            chat.check_frame(tok, ids, effort, "absent")
    for altered in (ids + [36, 37], ids + [7, 8], ids + [1234] * 3584):
        with pytest.raises(ValueError):
            chat.check_frame(tok, altered, None, "absent")


@pytest.mark.parametrize(
    "change",
    [
        dict(reasoning=""),
        dict(visible="check"),
        dict(ids=[]),
        dict(ids=["bad"]),
        dict(ids=[chat.CALL_ID] * 2),
        dict(name="weigh_bin"),
        dict(arguments=""),
        dict(arguments='{"bin":"A8"}'),
    ],
)
def test_parser_faults(change):
    fields = dict(
        reasoning="check", visible=None, ids=[chat.CALL_ID], name=chat.NAME, arguments=chat.ARGUMENTS
    )
    chat.check_parsed("auto", **fields)
    with pytest.raises(ValueError):
        chat.check_parsed("auto", **(fields | change))


def test_disabled_and_final_answer():
    chat.check_parsed("none", "check", "7", [], "", "")
    chat.check_parsed("result", "check", "blue", [], "", "")
    with pytest.raises(ValueError):
        chat.check_parsed("none", "check", "7", [chat.CALL_ID], chat.NAME, chat.ARGUMENTS)
    with pytest.raises(ValueError):
        chat.check_parsed("result", "check", "checkblue", [], "", "")


def test_followup_with_generated_id():
    b = chat.payload("max", "result", True, call_id="AbCdE1234")
    assert b["messages"][-1]["tool_call_id"] == "AbCdE1234"
    with pytest.raises(ValueError, match="result ID"):
        chat.payload("max", "result", True, call_id="junkAbCdE1234")
    b["tools"][0]["function"]["parameters"]["properties"].clear()
    assert "bin" in b["tools"][1]["function"]["parameters"]["properties"]
