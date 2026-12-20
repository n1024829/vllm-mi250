# SPDX-License-Identifier: Apache-2.0
"""Real-tokenizer Inkling grammar and raw-response preflight for T3."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from tests.helpers.inkling_api_contract import (
    reject_optimized_mode,
    require,
    validate_json,
    validate_tool,
    validate_tool_raw,
)

reject_optimized_mode()

import xgrammar as xgr
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser.parser_manager import ParserManager
from vllm.sampling_params import SamplingParams
from vllm.tokenizers import get_tokenizer
from vllm.v1.structured_output.backend_xgrammar import validate_xgrammar_grammar

MARKERS = (
    "<|message_model|>",
    "<|content_text|>",
    "<|content_thinking|>",
    "<|content_invoke_tool_json|>",
    "<|end_message|>",
)


def _tokenizer(checkpoint: str):
    return get_tokenizer(checkpoint, tokenizer_mode="inkling")


def _parser(tokenizer):
    parser_cls = ParserManager.get_parser(
        tool_parser_name="inkling",
        reasoning_parser_name="inkling",
        enable_auto_tools=True,
        tokenizer=tokenizer,
    )
    require(parser_cls is not None, "Inkling parser was not selected")
    parser = parser_cls(tokenizer)
    require(
        parser._reasoning_parser._parser_engine._is_inkling2,
        "configured parser is not the Inkling 2 engine",
    )
    return parser


def _compiler(tokenizer):
    # len(tokenizer) includes added Inkling control tokens; vocab_size does not.
    vocab_size = len(tokenizer)
    info = xgr.TokenizerInfo.from_huggingface(
        tokenizer,
        vocab_size=vocab_size,
        stop_token_ids=[tokenizer.eos_token_id],
    )
    return xgr.GrammarCompiler(info)


def _accepts(tokenizer, matcher, output: str) -> bool:
    token_ids = tokenizer.encode(output, add_special_tokens=False)
    token_ids = list(token_ids) + [tokenizer.eos_token_id]
    return all(matcher.accept_token(token_id) for token_id in token_ids) and (
        matcher.is_terminated()
    )


def prepare(checkpoint: str, request_path: str, output_path: str) -> None:
    reject_optimized_mode()
    tokenizer = _tokenizer(checkpoint)
    parser = _parser(tokenizer)
    request = ChatCompletionRequest.model_validate(
        json.loads(Path(request_path).read_text())
    )
    adjusted = parser.adjust_request(copy.deepcopy(request))
    require(adjusted.skip_special_tokens is False, adjusted)
    require(adjusted.response_format is None, adjusted)
    require(adjusted._grammar_from_parser is True, adjusted)
    structural_tag = adjusted.structured_outputs.structural_tag
    require(structural_tag, adjusted)
    validate_xgrammar_grammar(
        SamplingParams(structured_outputs=adjusted.structured_outputs)
    )
    compiler = _compiler(tokenizer)
    compiled = compiler.compile_structural_tag(structural_tag)

    marker_ids = {}
    for marker in MARKERS:
        marker_ids[marker] = tokenizer.convert_tokens_to_ids(marker)
        require(isinstance(marker_ids[marker], int), marker_ids)
        require(marker_ids[marker] < len(tokenizer), marker_ids)
        require(
            list(tokenizer.encode(marker, add_special_tokens=False))
            == [marker_ids[marker]],
            marker,
        )

    thinking = (
        "<|message_model|><|content_thinking|>plan<|end_message|>"
    )
    framed = (
        thinking
        + '<|message_model|><|content_text|>{"symbol":"He"}<|end_message|>'
    )
    zero_thinking = (
        '<|message_model|><|content_text|>{"symbol":"He"}<|end_message|>'
    )
    controls = {
        "thinking_and_frame": _accepts(
            tokenizer, xgr.GrammarMatcher(compiled), framed
        ),
        "zero_thinking_frame": _accepts(
            tokenizer, xgr.GrammarMatcher(compiled), zero_thinking
        ),
        "bare_json_after_thinking": _accepts(
            tokenizer,
            xgr.GrammarMatcher(compiled),
            thinking + '{"symbol":"He"}',
        ),
        "missing_model_role": _accepts(
            tokenizer,
            xgr.GrammarMatcher(compiled),
            thinking
            + '<|content_text|>{"symbol":"He"}<|end_message|>',
        ),
        "missing_end_frame": _accepts(
            tokenizer,
            xgr.GrammarMatcher(compiled),
            thinking + '<|message_model|><|content_text|>{"symbol":"He"}',
        ),
    }
    require(controls["thinking_and_frame"], controls)
    require(controls["zero_thinking_frame"], controls)
    require(not controls["bare_json_after_thinking"], controls)
    require(not controls["missing_model_role"], controls)
    require(not controls["missing_end_frame"], controls)

    report = {
        "tokenizer_class": type(tokenizer).__name__,
        "vocab_size": len(tokenizer),
        "eos_token_id": tokenizer.eos_token_id,
        "marker_ids": marker_ids,
        "structural_tag": structural_tag,
        "controls": controls,
    }
    Path(output_path).write_text(json.dumps(report, indent=2) + "\n")


def validate_live_json(
    checkpoint: str, response_path: str, preflight_path: str
) -> None:
    reject_optimized_mode()
    tokenizer = _tokenizer(checkpoint)
    preflight = json.loads(Path(preflight_path).read_text())
    compiled = _compiler(tokenizer).compile_structural_tag(
        preflight["structural_tag"]
    )
    payload = json.loads(Path(response_path).read_text())
    token_ids = payload["choices"][0].get("token_ids")
    require(token_ids, payload)
    matcher = xgr.GrammarMatcher(compiled)
    require(
        all(matcher.accept_token(token_id) for token_id in token_ids), payload
    )
    require(matcher.is_terminated(), payload)
    validate_json(response_path)


def validate_live_tool(checkpoint: str, response_path: str) -> None:
    reject_optimized_mode()
    tokenizer = _tokenizer(checkpoint)
    payload = json.loads(Path(response_path).read_text())
    validate_tool(response_path)
    token_ids = payload["choices"][0].get("token_ids")
    require(token_ids, payload)
    validate_tool_raw(token_ids, tokenizer, tokenizer.eos_token_id)


def main() -> None:
    reject_optimized_mode()
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare_parser = subparsers.add_parser("prepare")
    prepare_parser.add_argument("checkpoint")
    prepare_parser.add_argument("request")
    prepare_parser.add_argument("output")
    json_parser = subparsers.add_parser("validate-json")
    json_parser.add_argument("checkpoint")
    json_parser.add_argument("response")
    json_parser.add_argument("preflight")
    tool_parser = subparsers.add_parser("validate-tool")
    tool_parser.add_argument("checkpoint")
    tool_parser.add_argument("response")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.checkpoint, args.request, args.output)
    elif args.command == "validate-json":
        validate_live_json(args.checkpoint, args.response, args.preflight)
    else:
        validate_live_tool(args.checkpoint, args.response)


if __name__ == "__main__":
    main()
