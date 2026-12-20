"""Offline Mini rendering audit. Invoke with PYTHONPATH=.:tests and local assets."""
import argparse
import asyncio
import hashlib
import json
import os
import sys
from types import SimpleNamespace
import zipfile
from collections import Counter
from copy import deepcopy
import csv
from pathlib import Path
from unittest.mock import patch

from jinja2 import TemplateError
from cdna2 import serve
from cdna2.io import digest, read, save, sha
from cdna2.mini_frames import EOS, END, MODEL, TEXT, HELIUM_NAME
from cdna2.runtime import source_dir
from inkling_helpers.mini_cases import (
    CHOICES, ARMS, ANSWERS, candidate, fixtures, difference,
)
from scripts.mini_pinned import Frontend

LEVEL = dict(none=0, minimal=.1, low=.2, medium=.7, high=.9, xhigh=.99, max=.99)


def check_tool_fixtures(items):
    # Execute each real pytest fixture up to the HTTP boundary. Interrupt before I/O.
    from tiers.model.test_serving import TestMini
    class Captured(Exception):
        pass
    for mode in CHOICES:
        unused = {"inkling_helpers.inkling_api_preflight": SimpleNamespace(_tokenizer=None)}
        with patch.dict(sys.modules, unused), patch.object(serve, "call", side_effect=Captured) as call:
            try:
                TestMini().test_tool_choice(mode, (None, None), None)
            except Captured:
                assert call.call_args.args == ("/v1/chat/completions", items["tool/" + mode])
            else:
                raise AssertionError("Tool request was not observed")


def reference(t, body, effort):
    """Independent message framing for plain text, no enabled tools, no continuation."""
    if body.get("tools") and body.get("tool_choice") != "none" or body.get("continue_final_message"):
        return None
    roles = {"system": 200002, "user": 200000, "assistant": MODEL}
    parts, inserted = [], False
    for m in body["messages"]:
        if not inserted and m["role"] != "system":
            parts.append(("system", f"Thinking effort level: {effort:g}"))
            inserted = True
        parts.append((m["role"], m["content"]))
    ids = []
    for role, content in parts:
        ids.extend([roles[role], TEXT, *t.encode(content, add_special_tokens=False,
                                               split_special_tokens=True), END])
        if role == "assistant":
            ids.append(EOS)
    return ids


def variants(items):
    for key, body in items.items():
        yield key, "original", body, {}
    for key in ANSWERS:
        control = items[key]
        for effort in [None, *LEVEL, 0., .2, .375, .99, "0.2"]:
            for flag in (None, True, False):
                body = deepcopy(control)
                body.pop("reasoning_effort")
                kw = {}
                if effort in LEVEL:
                    body.update(reasoning_effort=effort)
                elif effort is not None:
                    kw["reasoning_effort"] = effort
                if flag is not None:
                    kw["enable_thinking"] = flag
                if kw:
                    body.update(chat_template_kwargs=kw)
                yield key, "effort", body, {}
        for value in (0, .2, "0.2", "bad"):
            yield key, "invalid-top", dict(control, reasoning_effort=value), {}
        for value in (-.01, 1, True, "bad"):
            body = dict(control, chat_template_kwargs={"reasoning_effort": value})
            body.pop("reasoning_effort")
            yield key, "invalid-kw", body, {}
        for flag in (False, True):
            yield key, "top-extra", dict(control, enable_thinking=flag), {}
            yield key, "conflict", dict(control, chat_template_kwargs={
                "reasoning_effort": "high", "enable_thinking": flag}), {}
        yield key, "remap", control, dict(remap={control["reasoning_effort"]: "medium"})
        yield key, "hide", dict(control, include_reasoning=False), {}
        yield key, "no-generation-flag", dict(control, add_generation_prompt=False), {}
        for arm in ARMS:
            yield key, arm, candidate(control, arm), {}
        yield key, "invalid-prefix", dict(candidate(control, "answer-first"), add_generation_prompt=True), {}
        for tools in (False, True):
            for mode in [None, *CHOICES]:
                body = dict(control, parallel_tool_calls=False)
                if tools:
                    body["tools"] = items["tool/none"]["tools"]
                else:
                    body.pop("tools", None)
                if mode is None:
                    body.pop("tool_choice", None)
                else:
                    body["tool_choice"] = items["tool/" + mode]["tool_choice"]
                invalid = not tools and mode in ("named", "required")
                yield key, "invalid-choice" if invalid else "tools", body, {}
    for mode in CHOICES:
        key = "tool/" + mode
        yield key, "exclude-none", items[key], dict(exclude=True)
        yield key, "parallel", dict(items[key], parallel_tool_calls=True), {}
        other = deepcopy(items[key])
        other["tools"].append(dict(type="function", function=dict(name="other", parameters={})))
        yield key, "second-tool", other, {}


def describe(ids):
    return dict(tokens=len(ids), sha256=digest(ids), declaration=200024 in ids,
                prefix=["model", "text"] if ids[-2:] == [MODEL, TEXT] else [],
                tail="end" if ids[-1] == END else "eos" if ids[-1] == EOS else "open")


async def matrix(f, items):
    t, v = f.tokenizer, f.v
    assert tuple(t.encode("get_helium_symbol", add_special_tokens=False)) == HELIUM_NAME
    assert v.DEFAULT_REASONING_EFFORT == .9 and v._NAMED_REASONING_EFFORT == LEVEL
    records, prompts, locks = [], {}, {}
    for key, kind, body, opts in variants(items):
        choice = body.get("tool_choice")
        flags = body.get("chat_template_kwargs", {})
        row = dict(fixture=key, variant=kind, request_sha256=digest(body), options=opts,
                   effort=body.get("reasoning_effort"), kwargs=flags,
                   tools=len(body.get("tools", [])), choice="named" if isinstance(choice, dict) else choice,
                   extra_enable=body.get("enable_thinking"), parallel=body.get("parallel_tool_calls", True),
                   include_reasoning=body.get("include_reasoning", True), budget=body["max_tokens"],
                   generation=body.get("add_generation_prompt", True),
                   continuation=body.get("continue_final_message", False))
        records.append(row)
        try:
            ids, req, params, sp, state = await f.render(body, **opts)
        except ValueError as exc:
            if not kind.startswith("invalid-"):
                raise
            row.update(rejected=type(exc).__name__, stage="encoder" if kind == "invalid-kw" else "request")
            continue
        assert not kind.startswith("invalid-"), kind
        kw = params.chat_template_kwargs
        effective = opts.get("remap", {}).get(row["effort"], row["effort"])
        requested = effective if effective is not None else flags.get("reasoning_effort")
        expected = LEVEL.get(requested, requested if requested is not None else .9)
        value = round(round(float(expected) * 1000) / 1000 * 100) / 100
        assert kw.get("reasoning_effort") == requested
        assert kw.get("enable_thinking") is flags.get("enable_thinking",
            None if effective is None else effective != "none")
        instruction = v._inkling2_effort_text(float(expected))
        assert instruction == f"Thinking effort level: {value:g}"
        rendered = t.decode(ids, skip_special_tokens=False)
        assert rendered.count("Thinking effort level: ") == 1 and instruction in rendered
        decl = bool(req.tools and req.tool_choice != "none")
        assert decl == (200024 in ids)
        assert state == ("text" if row["continuation"] else "between")
        assert ids[-2:] == [MODEL, TEXT] if row["continuation"] else ids[-1] == END
        assert sp["max_tokens"] == body["max_tokens"] and sp["temperature"] == 0
        assert not any(sp[k] for k in ("stop", "stop_token_ids", "ignore_eos", "min_tokens",
                                       "thinking_token_budget", "allowed_token_ids", "structured_outputs"))
        ref = reference(t, body, value)
        assert ref is None or ref == ids, key
        if kind == "original":
            prompts[key] = ids
        meta = describe(ids)
        row.update(native=meta, sampling=sp, effort_emitted=value,
                   state=state, reference=describe(ref) if ref is not None else None,
                   reasoning_end=v._inkling2_is_reasoning_end(f, ids),
                   api_choice="named" if isinstance(req.tool_choice, v.ChatCompletionNamedToolChoiceParam)
                   else req.tool_choice, template={k: val for k, val in kw.items() if k != "tools"},
                   template_tools=len(kw.get("tools") or []), vs_original=difference(prompts[key], ids))
        if kind == "original" or kind in ARMS:
            locks[key + "/" + kind] = dict(request=row["request_sha256"], prompt=meta["sha256"],
                                           count=len(ids), budget=sp["max_tokens"], state=state)
        # Publisher template gets literal request tools. The standard HF path uses the
        # resolved template kwargs (including the online exclude-none switch).
        hf = v.resolve_chat_template_kwargs(t, t.chat_template, kw, raise_on_unexpected=False)
        assert "enable_thinking" not in hf
        row["hf_keys"] = sorted(hf)
        for path, args in [("publisher", dict(flags, tools=body.get("tools"))), ("standard", hf)]:
            if path == "publisher" and row["effort"] is not None:
                args["reasoning_effort"] = row["effort"]
            try:
                other = t.apply_chat_template(body["messages"], tokenize=True, return_dict=False, **args)
            except (TemplateError, ValueError, TypeError) as exc:
                if requested != "0.2" and not row["continuation"]:
                    raise
                row[path] = dict(rejected=type(exc).__name__)
                continue
            row[path] = dict(describe(other), vs_native=difference(ids, other))
        if kind == "original" and not body.get("tools"):
            assert row["publisher"]["sha256"] == row["standard"]["sha256"] == digest(ids)
    return records, prompts, locks


def compare(root, items, prompts):
    recent = root / "runs/wiline-mi210-20261213T1008Z-mini"
    older = root / "runs/wiline-mi210-20261212T2209Z-overnight/downloads/final-1797127893296671809.zip"
    assert sha(older) == "4eda0489d1622e1935bba6b61ca142e3a2c20edc9540974f1790bc78edc3357e"
    audit = read(recent / "export-audit.json")
    comparisons = []
    def add(source, key, original, limit=None):
        body = items[key]
        # Recreate the historical digest only. No generation at diagnostic limits.
        if limit is not None:
            body = dict(body, max_tokens=limit)
        ids = prompts[key]
        gpu = {k: original[k] for k in ("prompt_tokens", "prompt_sha256", "request_sha256",
               "completion_tokens", "generated_sha256", "reasoning_tokens", "verdict") if k in original}
        actual = dict(prompt_tokens=len(ids), prompt_sha256=digest(ids), request_sha256=digest(body))
        checks = {k: gpu[k] == actual[k] for k in actual if k in gpu}
        assert checks and all(checks.values()), (source, key, checks)
        comparisons.append(dict(source=source, case=key, limit=body["max_tokens"], gpu=gpu,
                                offline=actual, match=checks))
    for label, path in [("old", older)] + list((name, recent / "exports" / name) for name in audit["exports"]):
        with zipfile.ZipFile(path) as z:
            if label == "old":
                manifest = json.loads(z.read("SHA256SUMS.json"))
                assert len(manifest) == 655 and all(hashlib.sha256(z.read(n)).hexdigest() == h
                                                    for n, h in manifest.items())
                ref = json.loads(z.read("results/choice-controls/reference.json"))
                add("old/reference", "tool/none", {"prompt_sha256": ref["input_hash"]})
                history = json.loads(z.read("results/choice-controls/summary.json"))["controls"]
                for row in history:
                    key = "tool/none"
                    body = dict(items[key], reasoning_effort=row["effort"], max_tokens=row["limit"])
                    assert digest(body) == row["request_sha256"]
                    comparisons.append(dict(source="old/choice-controls", case=key, limit=row["limit"],
                                            effort=row["effort"], gpu=row, offline={"request_sha256": digest(body)},
                                            match={"request_sha256": True}))
            else:
                assert sha(path) == audit["exports"][label]["sha256"]
            for name in z.namelist():
                if not name.endswith((".json", ".jsonl")):
                    continue
                data = z.read(name)
                if b'"request_sha256"' not in data and b'"prompt_sha256"' not in data:
                    continue
                rows = list(map(json.loads, data.splitlines())) if name.endswith("jsonl") else json.loads(data)
                if not isinstance(rows, list):
                    assert name == "results/choice-controls/summary.json", name
                    continue
                for row in rows:
                    if "case" in row and "reasoning_effort" in row:
                        add(label + "/" + name, row["case"] + "/" + row["reasoning_effort"],
                            row, row["max_tokens"])
    for mode, data in read(recent / "settled-models.json").items():
        for name in CHOICES:
            r = data["servers"]["off"]["choice-" + name + "_frames"]
            add(mode + "/settled", "tool/" + name, dict(prompt_tokens=r["prompt_count"],
                generated_sha256=r["generated_sha256"], completion_tokens=r["generated"]))
    def check_receipt(data):
        if isinstance(data, dict):
            if "prompt_sha256" in data:
                key = data["case"] + "/" + data.get("reasoning_effort", "none")
                add(file, key, data)
            for value in data.values():
                check_receipt(value)
        elif isinstance(data, list):
            for value in data:
                check_receipt(value)
    for file in ("settled-cases.json", "settled-models.json", "eager-case-checks.json",
                 "eager-progress.json", "eager-results.json", "eager-tools.json"):
        check_receipt(read(recent / file))
    return comparisons


async def run(root, out):
    assert __debug__ and os.environ.get("HF_HUB_OFFLINE") == "1"
    mini = root / "staging/mini-fcd43a4"
    out.mkdir(parents=True)
    f = Frontend(source_dir(root / "staging"), mini)
    items = fixtures()
    check_tool_fixtures(items)
    records, prompts, locks = await matrix(f, items)
    checks = compare(root, items, prompts)
    assert len(prompts) == 26
    assert locks == read(Path(__file__).parents[1] / "tests/inkling_helpers/mini_locks.json")
    with (out / "matrix.csv").open("x", newline="", encoding="utf8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["case", "variant", "effort", "kwargs", "choice", "tools", "status", "effective",
                         "native", "publisher", "standard", "state", "declaration", "first_publisher_diff",
                         "first_control_diff", "request_sha256", "prompt_sha256"])
        for r in records:
            native = r.get("native", {})
            publisher = r.get("publisher", {})
            writer.writerow([r["fixture"], r["variant"], r["effort"], json.dumps(r["kwargs"]), r["choice"],
                             r["tools"], r.get("stage", "rendered"), r.get("effort_emitted"), native.get("tokens"),
                             publisher.get("tokens"), r.get("standard", {}).get("tokens"), r.get("state"),
                             native.get("declaration"), publisher.get("vs_native", {}).get("first"),
                             r.get("vs_original", {}).get("first"), r["request_sha256"], native.get("sha256")])
    save(out / "matrix.json", records)
    save(out / "comparisons.json", checks)
    save(out / "locks.json", locks)
    from importlib.metadata import version
    save(out / "audit.json", dict(
        packages={k: version(k) for k in ("transformers", "tokenizers", "pydantic", "jinja2", "torch")},
        cpu=True, installed_vllm=False, source=f.hashes,
        files={p.name: sha(p) for p in mini.iterdir() if p.suffix in (".json", ".jinja")},
        matrix=len(records), invalid=sum("rejected" in x for x in records),
        comparison_counts=Counter(k for c in checks for k in c["match"]),
        low_vs_none=difference(prompts["screening-5/none"], prompts["screening-5/low"]),
        json_shapes=[dict(spaces=spaces, sorted=sort, chars=len(s),
                          payload_tokens=len(f.tokenizer.encode(s, add_special_tokens=False)))
                     for sort in (False, True) for spaces in (False, True)
                     for s in [json.dumps(read(serve.DATA / "prompts.json")["screening"][5]["json"],
                                          sort_keys=sort, separators=None if spaces else (",", ":"))]],
        launch=serve.serve_command(dict(runtime="plugin", api_validation=True)),
    ))
    print(len(records), "render rows", len(checks), "GPU comparisons")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    asyncio.run(run(args.original, args.out))
