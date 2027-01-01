"""Nano text fixtures for the 4K target-only chat checks. No tool execution."""

import re
from copy import deepcopy
from importlib.metadata import version

from vllm_cdna2.io import digest, sha
from vllm_cdna2.models.mistral5_nano import qualification as q
from vllm_cdna2.models.mistral5_nano.nano_full import require

NAME = "lookup_bin"
ARGUMENTS = '{"bin":"A7"}'
CALL_ID = "nano00001"
CHOICES = ("absent", "none", "auto_plain", "auto", "required", "named", "result")


def payload(effort, choice, stream, *, call_id=CALL_ID):
    """Fresh OpenAI request for one inert fixture."""
    if choice not in CHOICES:
        raise ValueError("Unknown fixture")
    messages = []
    body = dict(messages=messages, temperature=0, seed=121818, stream=stream, max_completion_tokens=512)
    if effort is not None:
        body["reasoning_effort"] = effort
    if choice in ("absent", "none", "auto_plain"):
        messages.append(dict(role="user", content="Reply with just the number 7."))
    else:
        messages.append(
            dict(role="user", content="Call lookup_bin for bin A7. Then reply with just its color.")
        )
    if choice == "absent":
        return body
    schema = dict(
        type="object",
        properties={"bin": dict(type="string", enum=["A7"])},
        required=["bin"],
        additionalProperties=False,
    )
    body["tools"] = [
        dict(
            type="function",
            function=dict(
                name=name, description=f"Get the {field} of a bin.", parameters=deepcopy(schema), strict=True
            ),
        )
        for name, field in [("weigh_bin", "weight"), (NAME, "color")]
    ]
    body["tool_choice"] = "auto" if choice == "auto_plain" else choice
    if choice == "named":
        body["tool_choice"] = dict(type="function", function=dict(name=NAME))
    if choice == "result":
        body["tool_choice"] = "auto"
        call = dict(type="function", id=call_id, function=dict(name=NAME, arguments=ARGUMENTS))
        messages.extend(
            [
                dict(role="assistant", content=None, tool_calls=[call]),
                dict(role="tool", tool_call_id=call_id, content='{"color":"blue"}'),
            ]
        )
        check_result(messages)
    return body


def valid_id(value):
    return isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9]{9}", value) is not None


def check_result(messages):
    """Match the raw fixture ID before vLLM takes the last nine characters."""
    (call,) = messages[-2]["tool_calls"]
    require(valid_id(call.get("id")) and messages[-1].get("tool_call_id") == call["id"], "Invalid result ID")


def render(tokenizer, parser, body):
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.renderers.mistral import _get_chat_template_kwargs, safe_apply_chat_template
    from vllm.tokenizers import mistral

    request = ChatCompletionRequest.model_validate(body)
    mistral.maybe_serialize_tool_calls(request)
    mistral.truncate_tool_call_ids(request)
    mistral.validate_request_params(request)
    tools = [tool.model_dump() for tool in request.tools] if request.tools else None
    params = request.build_chat_params(None, "auto").with_defaults(dict(tools=tools, tokenize=True))
    ids = safe_apply_chat_template(tokenizer, request.messages, **_get_chat_template_kwargs(params))
    adjusted = parser(
        tokenizer, request.tools, chat_template_kwargs=params.chat_template_kwargs
    ).adjust_request(request)
    grammar = adjusted.structured_outputs.grammar if adjusted.structured_outputs else None
    return ids, grammar, adjusted


def check_frame(tokenizer, ids, effort, choice):
    """Read the actual v15 settings block, even when the tools precede it."""
    require(len(ids) + 512 <= 4096 and ids[:1] == [1], "Invalid Nano prompt budget or BOS")
    require(ids.count(36) == ids.count(37) == 1, "Missing or duplicate model settings")
    start, end = ids.index(36), ids.index(37)
    effective = "high" if effort is None else effort
    require(
        effective in ("low", "high", "max")
        and tokenizer.decode(ids[start + 1 : end]) == '{"reasoning_effort": "' + effective + '"}',
        "Wrong effective effort",
    )
    markers = [i for i in ids if i < 1000]
    expected = [1]
    if choice != "absent":
        expected.extend([5, 6])
    expected.extend([36, 37, 3, 4])
    if choice == "result":
        expected.extend([9, 32, 2, 7, 8])
    require(markers == expected, "Wrong Nano control tokens")


def check_parsed(choice, reasoning, visible, ids, name, arguments):
    require(reasoning == "check", "Reasoning changed")
    if choice in ("auto", "required", "named"):
        require(not visible and name == NAME and arguments == ARGUMENTS, "Wrong call or leaked content")
        require(len(ids) == 1 and valid_id(ids[0]), "Invalid Mistral call ID")
    else:
        require(not ids and not name and not arguments, "Unexpected call")
        require(visible == ("blue" if choice == "result" else "7"), "Wrong visible answer")


def check_parser(tokenizer, parser, request, prompt, choice):
    """Feed synthetic v15 tokens through the installed pair. No HTTP or model."""

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    tokens = [34] + encode("check") + [35]
    if choice in ("auto", "required", "named"):
        tokens += [9] + encode(NAME) + [32] + encode(ARGUMENTS)
    else:
        tokens += encode("blue" if choice == "result" else "7")
    instance = parser(tokenizer, request.tools)
    if not request.stream:
        reasoning, visible, calls = instance.parse(
            tokenizer.decode(tokens), request, enable_auto_tools=True, model_output_token_ids=tokens
        )
        calls = calls or []
        require(len(calls) <= 1, "Extra calls")
        check_parsed(
            choice,
            reasoning,
            visible,
            [c.id for c in calls],
            calls[0].name if calls else "",
            calls[0].arguments if calls else "",
        )
        return
    reasoning = visible = name = arguments = ""
    ids = []
    for i, token in enumerate(tokens):
        delta = instance.parse_delta(
            tokenizer.decode([token]),
            [token],
            request,
            prompt_token_ids=prompt,
            finished=i == len(tokens) - 1,
        )
        if delta is None:
            continue
        reasoning += delta.reasoning or ""
        visible += delta.content or ""
        for part in delta.tool_calls or []:
            require(part.index == 0, "Wrong call index")
            if part.id is not None:
                ids.append(part.id)
            if part.function:
                name += part.function.name or ""
                arguments += part.function.arguments or ""
    check_parsed(choice, reasoning, visible, ids, name, arguments)


def runtime():
    require(
        version("vllm") == "0.35.0+rocm101"
        and version("transformers") == "5.25.1"
        and version("mistral-common") == "1.13.0",
        "Unexpected chat runtime",
    )
    require(
        {p.name for p in q.TOKENIZER.iterdir()} == {"config.json", "tekken.json"}
        and sha(q.TOKENIZER / "tekken.json")
        == "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c"
        and sha(q.TOKENIZER / "config.json")
        == "22a2a0baf3b99b9c8b0ef4f7f1e60e59a252b39f43e404a2883cc43eb745a3ba",
        "Wrong Nano tokenizer files",
    )
    import torch  # noqa: F401
    from vllm.parser.parser_manager import ParserManager
    from vllm.tokenizers.mistral import MistralTokenizer

    tokenizer = MistralTokenizer.from_pretrained(str(q.TOKENIZER))
    q.check_tokenizer(tokenizer)
    parser = ParserManager.get_parser(
        tool_parser_name="mistral", reasoning_parser_name="mistral", enable_auto_tools=True
    )
    require(
        tokenizer.version == 15
        and tokenizer.supports_grammar
        and parser.tool_parser_cls.__name__ == "MistralToolParser"
        and parser.reasoning_parser_cls.__name__ == "MistralParserReasoningAdapter",
        "Unexpected Mistral parser",
    )
    return tokenizer, parser


def audit():
    tokenizer, parser = runtime()
    records = []
    for effort in (None, "low", "high", "max"):
        for choice in CHOICES:
            for stream in (False, True):
                ids, grammar, request = render(tokenizer, parser, payload(effort, choice, stream))
                check_frame(tokenizer, ids, effort, choice)
                check_parser(tokenizer, parser, request, ids, choice)
                row = (effort, choice, ids, grammar)
                if stream:
                    require(records[-1] == row, "Stream changed prompt or grammar")
                else:
                    records.append(row)
    require(
        digest(records) == "ed3448967822757d857bf840d30880274c8c42a9479bf89176001f163bf7af9f",
        "Changed v15 input or grammar",
    )
    for effort in ("none", "minimal", "medium", "xhigh", "bad"):
        try:
            render(tokenizer, parser, payload(effort, "absent", False))
        except ValueError as exc:
            require("reasoning_effort" in str(exc), "Unrelated rejection")
        else:
            raise ValueError("Invalid effort accepted")
    # Send the mismatch directly to the installed stack, bypassing our fixture guard.
    bad = payload(None, "result", False)
    bad["messages"][-1]["tool_call_id"] = "nano00002"
    try:
        render(tokenizer, parser, bad)
    except ValueError as exc:
        require("Unexpected tool call id" in str(exc), "Unrelated rejection")
    else:
        raise ValueError("Unmatched result accepted")
    return dict(
        frames=2 * len(records), max_input=max(len(row[2]) for row in records), sha256=digest(records)
    )


if __name__ == "__main__":
    print(audit())
