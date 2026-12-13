"""Exercise pinned pure vLLM response paths with constructed Mini frames, offline."""

import argparse
import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Literal, NamedTuple

from inkling_helpers.inkling_api_contract import tool_choice
from pydantic import BaseModel
from tokenizers import Tokenizer

from cdna2.io import read, save, sha
from cdna2.mini_frames import CALL, END, EOS, MODEL, TEXT, THINK, summary
from cdna2.serve import MODEL as SERVED


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("mini", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    entry = args.source / "vllm/entrypoints"
    chat = entry / "openai/chat_completion"
    protocol = chat / "protocol.py"
    utils = entry / "serve/utils/tool_calls_utils.py"
    files = [
        protocol,
        utils,
        chat / "message_assembly.py",
        chat / "stream_processor.py",
        chat / "serving.py",
        args.source / "vllm/parser/inkling.py",
    ]
    assert sha(utils) == "e8e574f71b55a2fe2acc2be87e5dfe6969165fe8770dd9633f5b98222243016b"
    assert sha(files[4]) == "32430522fe5036821976ef94b82514ad31c6e5a20178100c58b4673851c66251"
    # Import only the pinned request types and pure functions. No installed engine.
    env = dict(
        OpenAIBaseModel=BaseModel,
        Literal=Literal,
        NamedTuple=NamedTuple,
        ChatCompletionResponseStreamChoice=type("Stream", (), {}),
        VLLMValidationError=lambda message, **kw: ValueError(message),
    )

    def extract(path, *names):
        body = [
            node
            for node in ast.walk(ast.parse(path.read_bytes()))
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names
        ]
        assert len(body) == len(names)
        for node in body:
            if node.name == "check_tool_usage":
                node.decorator_list = []
        module = ast.parse("from __future__ import annotations")
        module.body += body
        exec(compile(module, str(path), "exec"), env)

    extract(
        protocol, "ChatCompletionNamedFunction", "ChatCompletionNamedToolChoiceParam", "check_tool_usage"
    )
    named = env["ChatCompletionNamedToolChoiceParam"]
    named.model_rebuild(_types_namespace=env)
    extract(utils, "resolve_finish_reason", "maybe_filter_parallel_tool_calls")
    extract(chat / "message_assembly.py", "keeps_tool_calls", "_forces_tool_calls")
    extract(chat / "stream_processor.py", "ChatStreamStep", "ChatStreamProcessor")
    extract(files[-1], "count_reasoning_tokens", "_inkling2_is_reasoning_end")
    vocab = Tokenizer.from_file(str(args.mini / "tokenizer.json"))
    markers = (
        "MESSAGE_MODEL",
        "MESSAGE_USER",
        "MESSAGE_SYSTEM",
        "MESSAGE_TOOL",
        "CONTENT_TEXT",
        "CONTENT_THINKING",
        "END_MESSAGE",
        "CONTENT_MODEL_END_SAMPLING",
    )
    env.update({name: "<|" + name.lower() + "|>" for name in markers})
    tok = SimpleNamespace(
        eos_token_id=EOS,
        decode=vocab.decode,
        convert_ids_to_tokens=lambda ids: [vocab.id_to_token(i) for i in ids],
    )
    parser_state = SimpleNamespace(vocab=vocab.get_vocab())
    assert [
        vocab.token_to_id(x)
        for x in (
            "<|message_model|>",
            "<|content_thinking|>",
            "<|content_text|>",
            "<|end_message|>",
            "<|content_model_end_sampling|>",
            "<|content_invoke_tool_json|>",
        )
    ] == [MODEL, THINK, TEXT, END, EOS, CALL]
    fixture = Path(__file__).parents[1] / "tests/tiers/model/api_requests.json"
    request = read(fixture)["tool"]
    fn = request["tools"][0]["function"]["name"]
    assert request["max_tokens"] == 128
    results = []
    for mode in ("required", "named", "auto", "none"):
        choice = {"type": "function", "function": {"name": fn}} if mode == "named" else mode
        data = env["check_tool_usage"](None, dict(request, tool_choice=choice))
        if mode == "named":
            data["tool_choice"] = named.model_validate(choice)
        req = SimpleNamespace(**data)
        call = mode != "none"
        text = '{"name":"get_helium_symbol","args":{}}' if call else "He"
        ids = [
            MODEL,
            THINK,
            72,
            END,
            MODEL,
            CALL if call else TEXT,
            *vocab.encode(text, add_special_tokens=False).ids,
            END,
            EOS,
        ]
        msg = (
            {"tool_calls": [dict(type="function", function=dict(name=fn, arguments="{}"))]}
            if call
            else {"content": text}
        )
        for reason in ("stop", "length"):
            # Deliberately finish on a separate chunk from the parsed call.
            deltas = iter(
                [
                    SimpleNamespace(tool_calls=[SimpleNamespace(index=0)] if call else [], content=text),
                    SimpleNamespace(tool_calls=[], content=None),
                ]
            )
            processor = env["ChatStreamProcessor"](
                req,
                SimpleNamespace(parse_delta=lambda **kw: next(deltas)),
                enable_auto_tools=True,
                parser_cls=SimpleNamespace(tool_parser_cls=object),
            )
            assert processor.keep_tool_calls == call
            assert processor.step("", ids[:-1], None, []).finish_reason is None
            streamed = processor.step("", ids[-1:], reason, []).finish_reason
            finish = env["resolve_finish_reason"](reason, req, call)
            assert streamed == finish
            payload = dict(model=SERVED, choices=[dict(token_ids=ids, message=msg, finish_reason=finish)])
            try:
                row = tool_choice(payload, tok, mode)
            except AssertionError:
                assert reason == "length" and finish == reason
                row = dict(choice=mode, raw_finish=finish)
            else:
                assert reason == "stop"
            results.append(dict(row, streamed=streamed, accepted=reason == "stop"))
    states = []
    for limit in (128, 256, 2386):
        ids = [MODEL, THINK] + [72] * (limit - 2)
        for completed in (False, True):
            if completed:
                ids += [END, MODEL, TEXT, 73, END, EOS]
            info = summary(
                dict(
                    choices=[
                        dict(message={}, token_ids=ids, finish_reason="stop" if completed else "length")
                    ]
                )
            )
            assert env["count_reasoning_tokens"](parser_state, ids) == info["reasoning_count"] == limit - 2
            # EOS itself is a new terminal in the reverse scan, not a text block.
            info["parser_before_eos"] = env["_inkling2_is_reasoning_end"](
                parser_state, ids[:-1] if completed else ids
            )
            info["parser_at_end"] = env["_inkling2_is_reasoning_end"](parser_state, ids)
            assert info["parser_before_eos"] is completed and not info["parser_at_end"]
            states.append(info)
    save(
        args.output,
        dict(
            synthetic=True,
            installed_runtime=False,
            parsed_deltas_simulated=True,
            sources={p.name: sha(p) for p in files},
            cases=results,
            parser_states=states,
        ),
    )


if __name__ == "__main__":
    main()
