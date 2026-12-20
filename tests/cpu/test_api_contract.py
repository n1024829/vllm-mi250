# SPDX-License-Identifier: Apache-2.0
import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.helpers import inkling_api_contract
from tests.helpers.inkling_api_contract import (
    TOOL_SCHEMA,
    _validate_tool_calls,
    normalize_answer,
    validate_chat,
    validate_json,
    validate_tool,
    validate_tool_raw,
)
from vllm_cdna2.serve import MODEL


def _response(message: dict, finish_reason: str = "stop") -> dict:
    return {
        "model": MODEL,
        "choices": [{"message": message, "finish_reason": finish_reason}],
    }


def test_api_contract_accepts_separated_reasoning_answer_tool_and_json(tmp_path):
    reasoning = {"reasoning": "Helium is a chemical element."}
    chat = tmp_path / "chat.json"
    chat.write_text(json.dumps(_response({**reasoning, "content": "He"})))
    assert validate_chat(str(chat))["content"] == "He"

    tool = tmp_path / "tool.json"
    tool.write_text(
        json.dumps(
            _response(
                {
                    **reasoning,
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "get_helium_symbol", "arguments": "{}"},
                        }
                    ],
                },
                "tool_calls",
            )
        )
    )
    assert validate_tool(str(tool))["tool_calls"]

    structured = tmp_path / "json.json"
    structured.write_text(json.dumps(_response({**reasoning, "content": '{"symbol":"He"}'})))
    assert validate_json(str(structured))["content"] == '{"symbol":"He"}'


@pytest.mark.parametrize(
    "message,finish,validator",
    [
        ({"content": "He"}, "stop", validate_chat),
        ({"reasoning": "thinking", "content": "He"}, "length", validate_chat),
        (
            {"reasoning": "thinking", "content": "<|content_text|>He"},
            "stop",
            validate_chat,
        ),
        (
            {"reasoning": "thinking", "content": "<|content_image|>He"},
            "stop",
            validate_chat,
        ),
        (
            {"reasoning": "thinking", "content": "<|content_xml|>He"},
            "stop",
            validate_chat,
        ),
        ({"reasoning": "thinking", "content": None}, "tool_calls", validate_tool),
        (
            {"reasoning": "thinking", "content": '{"symbol":"Xe"}'},
            "stop",
            validate_json,
        ),
    ],
)
def test_api_contract_rejects_unparsed_or_incorrect_output(tmp_path, message, finish, validator):
    path = tmp_path / "response.json"
    path.write_text(json.dumps(_response(message, finish)))
    with pytest.raises(AssertionError):
        validator(str(path))


@pytest.mark.parametrize("module", ["inkling_api_contract", "inkling_api_preflight"])
def test_api_validators_reject_python_optimization(module):
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(
            [str(Path(inkling_api_contract.__file__).resolve().parents[1]), os.environ.get("PYTHONPATH", "")]
        ),
    )
    proc = subprocess.run(
        [sys.executable, "-O", "-c", f"import helpers.{module}"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0, proc.stdout + proc.stderr
    assert "PYTHONOPTIMIZE" in proc.stdout + proc.stderr


@pytest.mark.parametrize("module", ["inkling_api_contract", "inkling_api_preflight"])
def test_api_validators_have_no_optimizable_asserts(module):
    tree = ast.parse(Path(inkling_api_contract.__file__).with_name(f"{module}.py").read_text())
    asserts = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert not asserts, [node.lineno for node in asserts]


def test_api_contract_accepts_exact_normalized_he(tmp_path):
    path = tmp_path / "chat.json"
    path.write_text(json.dumps(_response({"reasoning": "thinking", "content": "  Ｈｅ\n"})))
    assert normalize_answer("  Ｈｅ\n") == "he"
    assert validate_chat(str(path))["content"] == "Ｈｅ"


def test_api_contract_rejects_he_substring_answer(tmp_path):
    path = tmp_path / "chat.json"
    path.write_text(
        json.dumps(
            _response(
                {
                    "reasoning": "thinking",
                    "content": "He is not the symbol; the symbol is Xe.",
                }
            )
        )
    )
    with pytest.raises(AssertionError):
        validate_chat(str(path))


def test_api_contract_json_accepts_zero_thinking_blocks(tmp_path):
    path = tmp_path / "json.json"
    path.write_text(json.dumps(_response({"content": '{"symbol":"He"}'})))
    assert validate_json(str(path))["reasoning"] == ""


def _tool_call(name="get_helium_symbol", arguments="{}") -> dict:
    return {
        "id": "call_1",
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def test_api_contract_tool_requires_exactly_one_call(tmp_path):
    path = tmp_path / "tool.json"
    path.write_text(
        json.dumps(
            _response(
                {"reasoning": "thinking", "tool_calls": [_tool_call(), _tool_call()]},
                "tool_calls",
            )
        )
    )
    with pytest.raises(AssertionError):
        validate_tool(str(path))


def test_api_contract_tool_validates_all_calls_against_schema():
    _validate_tool_calls([_tool_call(), _tool_call()], TOOL_SCHEMA, require_one=False)
    with pytest.raises(Exception):
        _validate_tool_calls(
            [_tool_call(), _tool_call("undeclared")],
            TOOL_SCHEMA,
            require_one=False,
        )
    with pytest.raises(Exception):
        _validate_tool_calls(
            [_tool_call(arguments='{"unexpected":1}')],
            TOOL_SCHEMA,
            require_one=False,
        )


class _RawTokenizer:
    eos_token_id = 0

    def __init__(self):
        self.tokens = {
            0: "<|endoftext|>",
            1: "<|message_model|>",
            2: "<|content_thinking|>",
            3: "plan",
            4: "<|end_message|>",
            5: "<|content_invoke_tool_json|>",
            6: '{"name":"get_helium_symbol","args":{}}',
            7: "junk",
            8: "<|endoftext|>",
            9: "<|content_text|>",
            10: "He",
        }

    def convert_ids_to_tokens(self, token_ids):
        return [self.tokens[token_id] for token_id in token_ids]

    def decode(self, token_ids, skip_special_tokens=True):
        tokens = [self.tokens[token_id] for token_id in token_ids]
        if skip_special_tokens:
            tokens = [token for token in tokens if not (token.startswith("<|") and token.endswith("|>"))]
        return "".join(tokens)


def test_api_contract_tool_raw_frame_rejects_malformed_frames():
    tokenizer = _RawTokenizer()
    valid = [1, 2, 3, 4, 1, 5, 6, 4, 0]
    assert validate_tool_raw(valid, tokenizer, 0)["raw_tool_wrapper"]["name"] == ("get_helium_symbol")
    zero_thinking = [1, 5, 6, 4, 0]
    assert validate_tool_raw(zero_thinking, tokenizer, 0)["raw_tool_wrapper"]["name"] == "get_helium_symbol"
    # A narrated model message and a tool name may precede the JSON payload.
    narrated = [1, 7, 4, 1, 7, 5, 6, 4, 1, 7, 4, 0]
    assert validate_tool_raw(narrated, tokenizer, 0)["raw_tool_wrapper"]["args"] == {}
    with pytest.raises(AssertionError):
        validate_tool_raw(valid + [7], tokenizer, 0)
    with pytest.raises(AssertionError):
        validate_tool_raw(valid[:6] + [5, 6, 4, 0], tokenizer, 0)
    with pytest.raises(AssertionError):
        validate_tool_raw([7] + valid, tokenizer, 0)
    with pytest.raises(AssertionError):
        validate_tool_raw([1, 2, 3, 4, 5, 6, 4, 0], tokenizer, 0)
    with pytest.raises(AssertionError):
        validate_tool_raw([1, 2, 1, 3, 4, 1, 5, 6, 4, 0], tokenizer, 0)
    with pytest.raises(Exception):
        validate_tool_raw([1, 5, 6, 8, 4, 0], tokenizer, 0)


@pytest.mark.parametrize("mode", ["auto", "none", "required", "named"])
def test_choice_contract(mode):
    validate = inkling_api_contract.tool_choice
    tok = _RawTokenizer()
    result = _response(
        {"tool_calls": [_tool_call()], "content": "junk"}, "stop" if mode == "named" else "tool_calls"
    )
    choice = result["choices"][0]
    choice["token_ids"] = [1, 9, 7, 4, 1, 5, 6, 4, 0]
    if mode == "none":
        with pytest.raises(AssertionError):
            validate(result, tok, mode)
    else:
        assert not validate(result, tok, mode)["constrained_decoding_verified"]
        with pytest.raises(AssertionError):
            validate(result, tok, mode, strict=True)
        choice["token_ids"] = [1, 5, 6, 4, 0]
        choice["message"].pop("content")
        assert validate(result, tok, mode, strict=True)["count"] == 1
    plain = _response({"content": "He"})
    plain["choices"][0]["token_ids"] = [1, 9, 10, 4, 0]
    if mode in ("named", "required"):
        with pytest.raises(AssertionError):
            validate(plain, tok, mode)
    else:
        assert validate(plain, tok, mode)["count"] == 0


@pytest.mark.parametrize("fault", ["wrong", "multiple", "malformed", "schema", "eos", "finish", "raw"])
def test_choice_failures(fault):
    from jsonschema.exceptions import ValidationError

    call = _tool_call()
    result = _response({"tool_calls": [call]}, "stop")
    choice = result["choices"][0]
    choice["token_ids"] = [1, 5, 6, 4, 0]
    if fault == "wrong":
        call["function"]["name"] = "other"
    if fault == "multiple":
        choice["message"]["tool_calls"].append(call)
    if fault == "malformed":
        call["function"]["arguments"] = "{"
    if fault == "schema":
        call["function"]["arguments"] = '{"bad":1}'
    if fault == "eos":
        choice["token_ids"].append(7)
    if fault == "finish":
        choice["finish_reason"] = "tool_calls"
    if fault == "raw":
        choice["token_ids"][2] = 7
    with pytest.raises((AssertionError, ValueError, ValidationError)):
        inkling_api_contract.tool_choice(result, _RawTokenizer(), "named")


@pytest.mark.parametrize("mode", ["named", "required", "auto", "none"])
@pytest.mark.parametrize(
    "fault", ["valid", "length", "inverted", "missing-eos", "leak", "missing-end", "duplicate"]
)
def test_native_completion(mode, fault):
    call = mode != "none"
    finish = "stop" if mode in ("named", "none") else "tool_calls"
    msg = {"tool_calls": [_tool_call()]} if call else {"content": "He"}
    data = _response(msg, finish)
    choice = data["choices"][0]
    ids = choice["token_ids"] = [1, 2, 3, 4, 1, *([5, 6] if call else [9, 10]), 4, 0]
    if fault == "valid":
        row = inkling_api_contract.tool_choice(data, _RawTokenizer(), mode)
        assert row["contract"] == "vllm-0.35.0-native" and row["raw_finish"] == finish
        return
    if fault == "length":
        choice["finish_reason"] = "length"
    elif fault == "inverted":
        choice["finish_reason"] = "stop" if finish == "tool_calls" else "tool_calls"
    elif fault == "missing-eos":
        ids.pop()
    elif fault == "leak":
        msg["content"] = "plan"
    elif fault == "missing-end":
        ids.pop(-2)
    else:
        ids[-1:-1] = [1, 5, 6, 4]
        msg.setdefault("tool_calls", []).append(_tool_call())
    with pytest.raises(AssertionError):
        inkling_api_contract.tool_choice(data, _RawTokenizer(), mode)
