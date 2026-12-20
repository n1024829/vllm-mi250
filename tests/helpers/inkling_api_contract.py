# SPDX-License-Identifier: Apache-2.0
"""Shared validators for the Inkling 2 Mini OpenAI serving smoke."""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

from jsonschema import Draft202012Validator

from vllm_cdna2.models.inkling2_mini.mini_frames import CONTRACT, expected_finish
from vllm_cdna2.serve import MODEL


def require(condition: bool, message: object) -> None:
    """Fail explicitly; unlike assert, this remains active under python -O."""
    if not condition:
        raise AssertionError(message)


def reject_optimized_mode() -> None:
    if sys.flags.optimize:
        raise RuntimeError("API validators require PYTHONOPTIMIZE=0")


reject_optimized_mode()

CONTROL_MARKERS = (
    "<|endoftext|>",
    "<|message_model|>",
    "<|message_user|>",
    "<|message_system|>",
    "<|message_tool|>",
    "<|content_image|>",
    "<|content_xml|>",
    "<|content_text|>",
    "<|content_thinking|>",
    "<|content_invoke_tool_json|>",
    "<|content_invoke_tool_text|>",
    "<|content_tool_error|>",
    "<|content_model_end_sampling|>",
    "<|end_message|>",
)
TOOL_SCHEMA = {
    "type": "object",
    "properties": {},
    "required": [],
    "additionalProperties": False,
}


def _load(path: str) -> dict:
    return json.loads(Path(path).read_text())


def _choice(payload: dict) -> tuple[dict, dict]:
    require(payload["model"] == MODEL, payload)
    require(len(payload["choices"]) == 1, payload)
    return payload["choices"][0], payload["choices"][0]["message"]


def _reasoning(message: dict, *, required: bool = True) -> str:
    reasoning = message.get("reasoning") or message.get("reasoning_content") or ""
    if required:
        require(reasoning.strip(), message)
    return reasoning


def normalize_answer(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split()).casefold()


def _no_control_markers(message: dict) -> None:
    serialized = json.dumps(message)
    leaked = [marker for marker in CONTROL_MARKERS if marker in serialized]
    require(not leaked, {"leaked": leaked, "message": message})


def validate_chat(path: str) -> dict:
    choice, message = _choice(_load(path))
    content = (message.get("content") or "").strip()
    reasoning = _reasoning(message)
    require(normalize_answer(content) == "he", message)
    require(choice["finish_reason"] == "stop", choice)
    _no_control_markers(message)
    return {"reasoning": reasoning, "content": content}


def _validate_tool_calls(calls: list[dict], schema: dict, *, require_one: bool = True) -> None:
    if require_one:
        require(len(calls) == 1, calls)
    validator = Draft202012Validator(schema)
    for call in calls:
        require(call.get("type") == "function", call)
        function = call.get("function") or {}
        require(function.get("name") == "get_helium_symbol", call)
        arguments = json.loads(function.get("arguments", ""))
        validator.validate(arguments)


def validate_tool(path: str, schema: dict | None = None) -> dict:
    choice, message = _choice(_load(path))
    calls = message.get("tool_calls") or []
    _validate_tool_calls(calls, schema or TOOL_SCHEMA)
    require(choice["finish_reason"] == "tool_calls", choice)
    _no_control_markers(message)
    return {"tool_calls": calls}


def validate_tool_raw(token_ids: list[int], tokenizer, eos_token_id: int) -> dict:
    """Allow surrounding Inkling prose frames and require one complete model tool call."""
    require(token_ids, "tool response did not return token IDs")
    require(token_ids[-1] == eos_token_id, "missing terminal EOS")
    require(eos_token_id not in token_ids[:-1], "tool response continued past EOS")
    tokens = tokenizer.convert_ids_to_tokens(token_ids)
    role = "<|message_model|>"
    require(tokens[0] == role, "response must open a model message")
    thinking = "<|content_thinking|>"
    opener = "<|content_invoke_tool_json|>"
    closer = "<|end_message|>"
    require(tokens.count(opener) == 1, tokens)  # parallel_tool_calls=false

    # Marker hygiene inside thinking frames, wherever they appear.
    index = 0
    while index < len(tokens):
        if tokens[index] == thinking:
            try:
                end = tokens.index(closer, index + 1)
            except ValueError as exc:
                raise AssertionError("incomplete thinking frame") from exc
            body = tokens[index + 1 : end]
            require(
                not any(token in CONTROL_MARKERS for token in body),
                {"control_marker_in_thinking": body},
            )
            index = end + 1
        else:
            index += 1

    start = tokens.index(opener)
    # A tool name may occur between the model role and the JSON opener.
    markers = [token for token in tokens[:start] if token in CONTROL_MARKERS]
    require(markers and markers[-1] == role, "tool frame is missing its model role")
    try:
        end = tokens.index(closer, start + 1)
    except ValueError as exc:
        raise AssertionError("incomplete tool frame") from exc
    payload = tokenizer.decode(token_ids[start + 1 : end], skip_special_tokens=False)

    def unique(items):
        require(len(items) == len(dict(items)), "duplicate tool JSON key")
        return dict(items)

    wrapper = json.loads(payload, object_pairs_hook=unique)
    require(isinstance(wrapper, dict), wrapper)
    require(wrapper.get("name") == "get_helium_symbol" and isinstance(wrapper.get("args"), dict), wrapper)
    _validate_tool_calls(
        [
            {
                "type": "function",
                "function": {
                    "name": wrapper["name"],
                    "arguments": json.dumps(wrapper.get("args", {})),
                },
            }
        ],
        TOOL_SCHEMA,
    )
    return {"raw_tool_wrapper": wrapper}


def validate_json(path: str) -> dict:
    choice, message = _choice(_load(path))
    reasoning = _reasoning(message, required=False)
    content = (message.get("content") or "").strip()
    require(json.loads(content) == {"symbol": "He"}, message)
    require(choice["finish_reason"] == "stop", choice)
    _no_control_markers(message)
    return {"reasoning": reasoning, "content": content}


def main() -> None:
    reject_optimized_mode()
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("chat", "tool", "json"))
    parser.add_argument("response", type=Path)
    args = parser.parse_args()
    result = globals()[f"validate_{args.kind}"](str(args.response))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()


def _visible_frames(ids, tokens, tokenizer):
    """Only complete text blocks can account for parsed visible output."""
    index, visible = 0, []
    while index < len(ids) - 1:
        require(tokens[index] == "<|message_model|>", "missing model role")
        start = index + 1
        require(start < len(ids) - 1, "missing content")
        try:
            end = tokens.index("<|end_message|>", start)
        except ValueError as exc:
            raise AssertionError("unfinished message") from exc
        kind = tokens[start]
        if kind not in ("<|content_thinking|>", "<|content_text|>", "<|content_invoke_tool_json|>"):
            # The raw API also permits an explicit name before the JSON opener.
            require("<|content_invoke_tool_json|>" in tokens[start:end], "unknown frame")
            opener = tokens.index("<|content_invoke_tool_json|>", start)
            require(
                tokenizer.decode(ids[start:opener], skip_special_tokens=False).strip() == "get_helium_symbol",
                "wrong frame name",
            )
            start = opener
        require(not any(t in CONTROL_MARKERS for t in tokens[start + 1 : end]), "nested control marker")
        if kind == "<|content_text|>":
            visible.append(tokenizer.decode(ids[start + 1 : end], skip_special_tokens=False))
        index = end + 1
    return "".join(visible).strip()


def tool_choice(payload, tokenizer, mode, *, strict=False):
    """Validate one generated response. Even a perfect frame cannot prove enforcement."""
    require(mode in ("named", "required", "auto", "none"), mode)
    choice, message = _choice(payload)
    ids = choice.get("token_ids")
    require(
        ids and ids[-1] == tokenizer.eos_token_id and tokenizer.eos_token_id not in ids[:-1],
        "missing or premature EOS",
    )
    tokens = tokenizer.convert_ids_to_tokens(ids)
    calls = message.get("tool_calls") or []
    count = tokens.count("<|content_invoke_tool_json|>")
    require(count == len(calls) and count <= 1, "raw/parsed count mismatch")
    require("<|content_invoke_tool_text|>" not in tokens, "unexpected text tool frame")
    _no_control_markers(message)
    visible = (message.get("content") or "").strip()
    require(visible == _visible_frames(ids, tokens, tokenizer), "raw and parsed visible output differ")
    require(not re.search(r"</?think>|<\|(?:analysis|reasoning)\|>", visible, re.I), "reasoning leakage")
    require(not (mode == "none" and count) and (count or mode in ("auto", "none")), "wrong call count")
    require(choice["finish_reason"] == expected_finish(mode, count), "wrong native finish reason")
    if count:
        raw = validate_tool_raw(ids, tokenizer, tokenizer.eos_token_id)["raw_tool_wrapper"]
        _validate_tool_calls(calls, TOOL_SCHEMA)
        parsed = calls[0]["function"]
        require(parsed["name"] == raw["name"] and json.loads(parsed["arguments"]) == raw["args"], parsed)
        if strict:
            require(
                tokens.count("<|message_model|>") == 1 and not message.get("content"), "surrounding prose"
            )
    else:
        require((message.get("content") or "").strip(), "missing visible control response")
    return dict(
        choice=mode,
        count=count,
        name=calls[0]["function"]["name"] if count else None,
        finish=choice["finish_reason"],
        raw_finish=choice["finish_reason"],
        contract=CONTRACT,
        constrained_decoding_verified=False,
    )
