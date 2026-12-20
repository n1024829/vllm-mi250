"""Run selected pinned vLLM definitions on CPU. No vLLM installation or engine.

Source digest is checked before exec. Keep the request model, validators, kwargs
merges, online path, Inkling encoder, HF kwarg filter and scheduler stop check.
Only the text-only, unconstrained chat subset is supported. See substitutions
in load() and Frontend. Sampling is captured at the from_optional boundary.
"""

import ast
import contextlib
import dataclasses
import functools
import inspect
import logging
import runpy
import time
import typing
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest.mock import Mock

import jinja2.ext
import jinja2.meta
import jinja2.sandbox
import pydantic
from transformers import AutoTokenizer

from vllm_cdna2.cli.compat import check_release
from vllm_cdna2.io import read, sha
from vllm_cdna2.models.inkling2_mini.mini_frames import EOS


class OpenAIBaseModel(pydantic.BaseModel, extra="allow"):
    pass


def unconstrained(structured, response):
    if structured is not None or response is not None:
        raise ValueError("This probe is only for unconstrained chat")


def load(root):
    check_release(root)
    src = root / "vllm"
    enc = "renderers/inkling_encoding.py"
    hashes = {enc: sha(src / enc)}
    env = dict(vars(typing))
    env.update(runpy.run_path(str(src / enc)))
    env.update(
        __name__=__name__,
        OpenAIBaseModel=OpenAIBaseModel,
        time=time,
        inspect=inspect,
        lru_cache=functools.lru_cache,
        jinja2=jinja2,
        contextlib=contextlib,
        field=dataclasses.field,
        logger=logging.getLogger(__name__),
        Field=pydantic.Field,
        PrivateAttr=pydantic.PrivateAttr,
        model_serializer=pydantic.model_serializer,
        model_validator=pydantic.model_validator,
        ChatCompletionMessageParam=dict,
        TopLogprobsParam=int,
        StopParam=list[str] | str,
        StopTokenIdsParam=list[int],
        BadWordsParam=list[str],
        ThinkingTokenBudget=int | None,
        AnyResponseFormat=dict,
        StructuredOutputsParams=dict,
        MMPayload=str,
        StreamOptions=dict,
        RepetitionDetectionParams=dict,
        _INT64_MIN=-(2**63),
        _INT64_MAX=2**63 - 1,
        PRIORITY_MIN=-(2**31),
        PRIORITY_MAX=2**31 - 1,
        random_uuid=lambda: "offline",
        validate_cache_salt=lambda _: None,
        resolve_return_mm_kwargs_alias=lambda data: data,
        structured_outputs_from_response_format=unconstrained,
        VLLMValidationError=lambda message, **kw: ValueError(message),
        ResponsesRequest=type("Responses", (), {}),
        TokenizeChatRequest=type("Tokenize", (), {}),
        RequestOutputKind=NS(FINAL_ONLY="final", DELTA="delta"),
        SamplingParams=NS(from_optional=lambda **kw: kw),
        _reused_prompt_token_ids=lambda *args: None,
        is_mistral_tokenizer=lambda t: False,
        is_mistral_tool_parser=lambda t: False,
        validate_request_mm_kwargs=lambda **kw: None,
        observe_request_render_duration=lambda *a: None,
        extract_prompt_components=lambda config, ids: NS(token_ids=ids),
        current_platform=NS(get_max_output_tokens=lambda size: None),
        ParserState=NS(REASONING="thinking", CONTENT="text", MESSAGE_HEADER="header"),
        RequestStatus=NS(FINISHED_STOPPED="stop", FINISHED_LENGTH_CAPPED="length"),
    )

    def take(rel, *names, owner=None):
        path = src / rel
        hashes[rel] = sha(path)
        tree = ast.parse(path.read_bytes())
        if owner:
            (tree,) = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == owner]
        mod = ast.parse("from __future__ import annotations")
        for n in tree.body:
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name):
                name = n.targets[0].id
            else:
                name = getattr(n, "name", None)
            if name in names:
                mod.body.append(n)
        assert len(mod.body) == len(names) + 1, rel
        exec(compile(mod, str(path), "exec"), env)

    take("multimodal/media/connector.py", "merge_media_io_kwargs")
    take(
        "renderers/params.py",
        "ReasoningEffort",
        "map_reasoning_effort",
        "merge_kwargs",
        "recursively_merge_kwargs",
        "ChatParams",
    )
    take("entrypoints/generate/base/protocol.py", "FunctionDefinition")
    take(
        "entrypoints/openai/chat_completion/protocol.py",
        "_coerce_tool_calls_to_list",
        "ChatCompletionToolsParam",
        "ChatCompletionNamedFunction",
        "ChatCompletionNamedToolChoiceParam",
        "ChatCompletionRequest",
    )
    for name in (
        "FunctionDefinition",
        "ChatCompletionToolsParam",
        "ChatCompletionNamedFunction",
        "ChatCompletionNamedToolChoiceParam",
        "ChatCompletionRequest",
    ):
        env[name].model_rebuild(_types_namespace=env)
    take(
        "renderers/inkling.py",
        "_NAMED_REASONING_EFFORT",
        "_resolve_reasoning_effort",
        "_resolve_inkling2_reasoning_effort",
        "_HfBackedTmlTokenizer",
    )
    take("renderers/inkling.py", "_render", owner="InklingRenderer")
    take("renderers/online_renderer.py", "render_chat", "preprocess_chat", owner="OnlineRenderer")
    take("utils/func_utils.py", "_supports_kw", "supports_kw")
    take(
        "renderers/hf.py",
        "AssistantTracker",
        "_resolve_chat_template_kwargs",
        "_cached_resolve_chat_template_kwargs",
        "_get_hf_base_chat_template_params",
        "resolve_chat_template_kwargs",
    )
    take("entrypoints/serve/utils/api_utils.py", "get_max_tokens")
    take("parser/engine/parser_engine.py", "adjust_request", owner="ParserEngine")
    take("parser/inkling.py", "INKLING_SPECIAL_TOKENS")
    take(
        "parser/inkling.py",
        "_inkling2_is_reasoning_end",
        "count_reasoning_tokens",
        "adjust_initial_state_from_prompt",
        owner="InklingParser",
    )
    take("v1/core/sched/utils.py", "check_stop")
    take("sampling_params.py", "update_from_generation_config", owner="SamplingParams")
    take("v1/engine/detokenizer.py", "update", owner="BaseIncrementalDetokenizer")
    take("entrypoints/serve/utils/tool_calls_utils.py", "resolve_finish_reason")
    return NS(**env), hashes


class Frontend:
    use_harmony = trust_request_mm_kwargs = trust_request_chat_template = False
    chat_template = None
    chat_template_content_format = "auto"
    enable_auto_tools = True
    default_chat_template_kwargs = None
    model_config = NS(enable_prompt_embeds=False, served_model_name="mini")

    def __init__(self, src, mini):
        self.v, self.hashes = load(src)
        v = self.v
        self.tokenizer = t = AutoTokenizer.from_pretrained(mini, local_files_only=True)
        self._is_inkling2 = read(mini / "config.json")["model_type"] in ("inkling2", "inkling2_loop")
        assert (
            self._is_inkling2
            and t.eos_token_id == read(mini / "generation_config.json")["eos_token_id"] == EOS
        )
        assert t.chat_template == (mini / "chat_template.jinja").read_text(encoding="utf8")
        self._inkling_tokenizer = v._HfBackedTmlTokenizer(t, split_special_tokens=True)
        self.vocab = t.get_vocab()
        self.generation = read(mini / "generation_config.json")
        self.renderer = self
        self.preprocess_chat = functools.partial(v.preprocess_chat, self)
        # No installed engine. Keep the actual adjustment used on unconstrained chat.
        self.parser = Mock(tool_parser_cls=object, reasoning_parser_cls=object, always_adjust_request=True)
        self.parser.return_value.adjust_request.side_effect = functools.partial(v.adjust_request, self)

    def get_tokenizer(self):
        return self.tokenizer

    def validate_chat_template(self, **kw):
        if kw["request_chat_template"] or "chat_template" in (kw["chat_template_kwargs"] or {}):
            raise ValueError("No template source overrides in probe")

    def validate_request_chat_template_kwargs(self, kw):
        if set(kw or {}) - {"reasoning_effort", "enable_thinking"}:
            raise ValueError("Out-of-scope keyword")

    async def render_chat_async(self, batch, params, tok_params, **kwargs):
        self.params = params
        return [batch[0]], [self.v._render(self, batch[0], params)]

    async def render(self, body, *, remap=None, exclude=False):
        self.reasoning_effort_map = remap or {}
        self.exclude_tools_when_tool_choice_none = exclude
        v = self.v
        self.parser.reset_mock()
        req = v.ChatCompletionRequest.model_validate(deepcopy(body))
        _, (ids,) = await v.render_chat(self, req, tok_params=object())
        cap = v.get_max_tokens(4096, req.model_dump()["max_tokens"], len(ids), {})
        sp = req.to_sampling_params(cap, {})
        stops = NS(**sp, _all_stop_token_ids=set(), _eos_token_id=None)
        v.update_from_generation_config(stops, self.generation, self.tokenizer.eos_token_id)
        sp.update(
            eos_token_id=stops._eos_token_id,
            all_stop_ids=sorted(stops._all_stop_token_ids),
            stop_token_ids=stops.stop_token_ids,
        )
        assert sp["skip_special_tokens"] is False and sp["all_stop_ids"] == [EOS]
        assert sp["eos_token_id"] == EOS
        self._engine = Mock()
        v.adjust_initial_state_from_prompt(self, ids)
        state = self._engine.reset.call_args
        state = state.kwargs["initial_state"] if state else "between"
        return ids, req, self.params, sp, state
