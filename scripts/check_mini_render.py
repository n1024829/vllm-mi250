"""Opt-in local CPU tests. No installed vLLM required. Set MINI_INPUT_ROOT."""
import ast
import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from cdna2 import serve
from cdna2.io import digest, read
from cdna2.mini_frames import MODEL, THINK, END, EOS, TEXT, CALL, HELIUM_NAME, summary
from cdna2.runtime import source_dir
from inkling_helpers.inkling_api_contract import tool_choice
from inkling_helpers.mini_cases import fixtures, candidate
from inkling_helpers import mini_probe as probe
from scripts.mini_pinned import Frontend
from scripts.mini_reasoning import matrix

BASE = Path(__file__).parents[1]
ROOT = Path(os.environ["MINI_INPUT_ROOT"]) / "staging"
frontend = Frontend(source_dir(ROOT), ROOT / "mini-fcd43a4")
v = frontend.v
t = frontend.tokenizer
items = fixtures()


def test_matrix():
    rows, ids, locks = asyncio.run(matrix(frontend, items))
    assert locks == read(BASE / "tests/inkling_helpers/mini_locks.json")
    assert len(rows) == 172 and sum("rejected" in r for r in rows) == 22
    assert ids["screening-5/low"][:9] == ids["screening-5/none"][:9]
    assert ids["screening-5/none"][9] == END != ids["screening-5/low"][9]
    for key in ("screening-5/none", "tool/none"):
        plain = ids[key]
        for row in (r for r in rows if r["fixture"] == key and "native" in r):
            if row["variant"] == "answer-first":
                assert row["native"]["sha256"] == digest(plain + [MODEL, TEXT])
                assert row["state"] == "text" and row["reasoning_end"]
            if row["variant"] in ("hide", "conflict", "exclude-none", "top-extra", "no-generation-flag"):
                assert row["native"]["sha256"] == digest(plain)
            if row["variant"] == "effort" and row["effort"] is None and not row["kwargs"]:
                assert row["effort_emitted"] == .9
            if row["variant"] == "tools" and row["api_choice"] == "none":
                assert row["native"]["sha256"] == digest(plain)
    assert all(r["publisher"]["tokens"] == 101 for r in rows
               if r["variant"] == "original" and r["fixture"].startswith("tool/"))


def terminal(ids, cap):
    req = NS(pooling_params=None, output_token_ids=ids, num_tokens=39+len(ids),
             num_output_tokens=len(ids), max_tokens=cap, status=None,
             sampling_params=NS(eos_token_id=EOS, stop_token_ids_set=set(),
                                min_tokens=0, repetition_detection=None))
    stopped = v.check_stop(req, 4096)
    return req.status if stopped else None


def test_json_accounting_witness():
    value = read(serve.DATA / "prompts.json")["screening"][5]["json"]
    text = json.dumps(value, separators=(",", ":"))
    encoded = t.encode(text, add_special_tokens=False)
    assert len(encoded) == 24 and len(text) == 47
    ids = [MODEL, THINK, *([11]*227), END, MODEL, TEXT, *encoded]
    assert len(ids) == 256 and terminal(ids, 256) == "length"
    assert v.count_reasoning_tokens(frontend, ids) == 227
    raw = dict(model=serve.MODEL, choices=[dict(token_ids=ids, message={"content": text}, finish_reason="length")])
    assert summary(raw)["state"] == "text" and not summary(raw)["eos"]
    with pytest.raises(AssertionError):
        tool_choice(raw, t, "none")
    # Keep the same budget. Free up exactly one or two positions.
    one = ids[:2] + ids[3:] + [END]
    assert terminal(one, 256) == "length"
    complete = one[:2] + one[3:] + [EOS]
    assert terminal(complete, 256) == "stop" and len(complete) == 256
    assert terminal(complete[:-1], 256) is None
    raw["choices"][0].update(token_ids=complete, finish_reason="stop")
    assert tool_choice(raw, t, "none")["finish"] == "stop"


@pytest.mark.parametrize("mode", ["required", "auto", "named", "none"])
def test_native_finish(mode):
    req = v.ChatCompletionRequest.model_validate(items["tool/" + mode])
    fn = req.tools[0].function.name
    name = t.encode(fn, add_special_tokens=False, split_special_tokens=True)
    assert tuple(name) == HELIUM_NAME
    wrapper = json.dumps(dict(name=fn, args={}), separators=(",", ":"))
    ids = [MODEL, THINK, 123, END, MODEL, *name, CALL,
           *t.encode(wrapper, add_special_tokens=False), END, EOS]
    msg = dict(tool_calls=[dict(type="function", function=dict(name=fn, arguments="{}"))])
    assert v.resolve_finish_reason("length", req, True) == "length"
    finish = v.resolve_finish_reason("stop", req, True)
    raw = dict(model=serve.MODEL, choices=[dict(token_ids=ids, message=msg, finish_reason=finish)])
    assert not summary(raw)["malformed"]
    if mode == "none":
        with pytest.raises(AssertionError):
            tool_choice(raw, t, mode)
    else:
        assert tool_choice(raw, t, mode)["count"] == 1
    ids[5] += 1
    assert summary(raw)["malformed"]
    with pytest.raises(AssertionError):
        tool_choice(raw, t, mode)


def test_repeated_and_unclosed():
    ids = [MODEL, THINK] + [32]*126
    assert terminal(ids, 128) == "length" and v.count_reasoning_tokens(frontend, ids) == 126
    spans = [MODEL, THINK, 22, END]*2 + [MODEL, TEXT, 31, END, EOS]
    assert v.count_reasoning_tokens(frontend, spans) == 2
    assert v._inkling2_is_reasoning_end(frontend, spans[:-1])
    assert not v._inkling2_is_reasoning_end(frontend, spans)


def test_detokenizer_stop_only_omits_eos_from_text():
    d = NS(token_ids=[], stop=[], include_stop_str_in_output=False, output_text="",
           decode_next=lambda x: t.decode([x], skip_special_tokens=False))
    d.num_output_tokens = lambda: len(d.token_ids)
    ids = [MODEL, TEXT, 33, END, EOS]
    v.update(d, ids, True)
    assert d.token_ids == ids
    assert d.output_text.endswith("<|end_message|>") and t.eos_token not in d.output_text


@pytest.mark.parametrize("key", probe.ANSWERS)
@pytest.mark.parametrize("arm", ["original", *probe.ARMS])
def test_guest_analysis(key, arm):
    body = items[key] if arm == "original" else candidate(items[key], arm)
    ids, *_ = asyncio.run(frontend.render(body))
    text = json.dumps(read(serve.DATA / "prompts.json")["screening"][5]["json"]) if key.startswith("screen") else "X"
    payload = t.encode(text, add_special_tokens=False)
    header = [] if arm == "answer-first" else [MODEL, TEXT]
    out = header + payload + [END, EOS]
    raw = dict(model=serve.MODEL, prompt_token_ids=ids,
               choices=[dict(message={"content":text}, token_ids=out, finish_reason="stop")],
               usage=dict(completion_tokens=len(out), prompt_tokens=len(ids),
                          completion_tokens_details=dict(reasoning_tokens=0)))
    assert probe.analyze(key, arm, body, raw, t)["complete"]
    raw["choices"][0].update(finish_reason="length")
    assert not probe.analyze(key, arm, body, raw, t)["complete"]
    with pytest.raises(ValueError):
        probe.analyze(key, arm, dict(body, max_tokens=512), raw, t)


def test_redacted_marker_scores():
    ids = probe.SCORES
    entry = dict(token="token_id:42", logprob=-.1, top_logprobs=[
        dict(token="token_id:"+str(i), logprob=-.2-j) for j,i in enumerate(ids)])
    row = dict(token_ids=[42], logprobs=dict(content=[entry]))
    audit = probe.marker_scores(row)
    assert [r["subset_rank"] for r in audit] == [1,2,3,4,5]
    assert "token_id" not in json.dumps(audit)
    entry["top_logprobs"][0]["logprob"] = float("nan")
    with pytest.raises(ValueError):
        probe.marker_scores(row)


# Also execute the existing native renderer golden test bodies against these
# extracted definitions. Keep separate from installed-runtime counts. Pillow
# is absent, so leave the two PIL-only cases for the actual runtime.
def collect_goldens():
    path = BASE / "tests/tiers/runtime_cpu/test_inkling_renderer.py"
    tree = ast.parse(path.read_bytes())
    env = {**vars(v), "pytest": pytest, "__name__": __name__,
           "InklingRenderer": type("InklingRenderer", (), {"_render": v._render})}
    tree.body = [node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            node.body = [x for x in node.body if getattr(x, "name", "") != "test_image_pil_part"]
    exec(compile(tree, str(path), "exec"), env)
    for name, value in env.items():
        if name.startswith(("Test", "test_")) or name == "inkling_tokenizer":
            globals()[name] = value


collect_goldens()
