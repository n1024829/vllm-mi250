"""Compare output budgets on fresh Mini prompts without changing any existing gate."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import re

from cdna2 import serve
from cdna2.io import digest, save
from cdna2.mini_frames import END, EOS, summary
from cdna2.models import MINI, model_shape, models

JSON_CASES = (
    ("forecast", "city", "Cardiff"),
    ("lookup", "code", "F2K4"),
    ("translate", "language", "Welsh"),
    ("convert", "unit", "litres"),
    ("timetable", "station", "York"),
    ("search", "topic", "astronomy"),
)
ELEMENTS = (
    ("neon", "Ne"), ("carbon", "C"), ("sodium", "Na"),
    ("oxygen", "O"), ("gold", "Au"), ("iron", "Fe"),
)


def cases(direct=False):
    from inkling_helpers.mini_cases import fixtures

    fixed = fixtures()
    for i, (name, key, value) in enumerate(() if direct else JSON_CASES):
        text = (f"Return only this JSON tool description, without invoking anything. "
                f"Name is {name} and arguments is an object with {key} {value}.")
        body = dict(fixed["screening-5/none"], messages=[dict(role="user", content=text)])
        yield f"json-{i}", body, (256, 320, 512), dict(name=name, arguments={key: value})
    for i, (element, symbol) in enumerate(ELEMENTS):
        body = deepcopy(fixed["tool/none"])
        fn = body["tools"][0]["function"]
        fn.update(name=f"get_{element}_symbol", description=f"Return the {element} symbol")
        body["messages"][0]["content"] = (
            f"What is the chemical symbol for {element}? Answer with just the symbol."
            if direct else f"Call {fn['name']} with no arguments."
        )
        yield f"symbol-{i}", body, (128, 192, 512), symbol


def correct(text, expected):
    if isinstance(expected, str):
        return bool(re.search(rf"\b{re.escape(expected)}\b", text))
    try:
        return json.loads(text) == expected
    except ValueError:
        return False


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def inspect(raw, tokenizer, key, body, expected, previous, *, direct=False):
    from jsonschema.exceptions import ValidationError
    from inkling_helpers.inkling_api_contract import tool_choice
    from inkling_helpers.mini_probe import installed

    choice, = raw["choices"]
    prompt, ids = raw["prompt_token_ids"], choice["token_ids"]
    usage = raw["usage"]
    need(len(prompt) == usage["prompt_tokens"] and 0 < len(ids) == usage["completion_tokens"]
         <= body["max_tokens"], "token accounting")
    sp = installed(body, tokenizer, prompt)
    need(sp["max_tokens"] == body["max_tokens"] and sp["reasoning_effort"] == body["reasoning_effort"]
         and not sp["continued"] and not sp["declaration"], "sampling or tool policy drift")
    frame = summary(raw)
    text = choice["message"].get("content") or ""
    try:
        tool_choice(raw, tokenizer, "none")
    except (AssertionError, ValueError, ValidationError):
        complete = False
    else:
        complete = (ids[-2:] == [END, EOS] and not frame["malformed"] and
                    frame["reasoning_agrees"] is True and frame["state"] == "ended")
    matched = previous is None or (len(ids) >= previous["generated"] and
                                    digest(ids[:previous["generated"]]) == previous["generated_sha256"])
    accuracy = dict(exact=text.strip() == expected) if direct else {}
    return dict(case=key, request_sha256=digest(body), prompt_sha256=digest(prompt), **accuracy,
                prompt_tokens=len(prompt), max_tokens=body["max_tokens"], token_match=matched,
                complete=complete, passed=complete and correct(text, expected), **frame)


def validate(report):
    rows = iter(report["checks"])
    direct = report.get("direct", False)
    for key, original, budgets, _ in cases(direct):
        prior = None
        for cap in budgets:
            row = next(rows, None)
            need(row and row["case"] == key and row["max_tokens"] == cap and
                 row["request_sha256"] == digest(dict(original, max_tokens=cap)), "request mismatch")
            need(0 < row["generated"] <= cap, "output length")
            need(prior is None or row["prompt_sha256"] == prior["prompt_sha256"], "changed prompt")
            if direct:
                need(type(row["exact"]) is bool and (not row["exact"] or not row["complete"] or row["passed"]),
                     "inconsistent symbol result")
            if row["passed"]:
                need(row["complete"] and row["raw_finish"] == "stop" and row["eos"] and
                     not row["malformed"] and row["visible_chars"] and row["reasoning_agrees"] and
                     row["raw_calls"] == row["parsed_calls"] == 0, "incorrect pass")
            prior = row
    need(next(rows, None) is None and report["graph_replay_verified"], "incomplete run")
    return dict(diagnostic=True, count=len(report["checks"]),
                failures=sum(not r["passed"] for r in report["checks"]),
                differing=sum(not r["token_match"] for r in report["checks"]))


def record_replay(out, dispatch, report, offset):
    """Bind the same post-start FULL observations to both worker and case checks."""
    log = out / "logs/server.log"
    counts = serve.graph_counts(log.read_bytes()[offset:].decode(errors="replace"))
    for name, data in (("dispatch", dispatch), ("receipt", report)):
        data.update(graph_replay_verified=counts.get("1", 0) >= 2, full_graph_counts=counts)
        save(out / (name + ".json"), data)


def run(out, *, direct=False):
    from cdna2.bench import build_identity
    from cdna2_inkling.ops import attention
    from inkling_helpers.inkling_api_preflight import _tokenizer

    need(attention.MINI_PARITY, "require Mini parity")
    tokenizer = _tokenizer("/model")
    trial = dict(runtime="plugin", checkpoint="/model", shape=model_shape(models()[MINI]),
                 tp=1, prefix_cache=False, api_validation=True, mode="decode-graph")
    out.mkdir()
    report = dict(diagnostic=True, checks=[], **build_identity())
    if direct:
        report["direct"] = True
    with serve.serving(trial, out) as dispatch:
        info = serve.call("/server_info?config_format=json")["vllm_config"]
        need(dispatch["method"] == "none" and len(dispatch["workers"]) == 1 and
             info["parallel_config"]["world_size"] == 1 and info["model_config"]["max_model_len"] == 4096
             and not info["cache_config"]["enable_prefix_caching"], "wrong profile")
        log = out / "logs/server.log"
        offset = log.stat().st_size
        for key, base, budgets, expected in cases(direct):
            last = None
            for cap in budgets:
                body = dict(base, max_tokens=cap)
                raw = serve.call("/v1/chat/completions", body, timeout=300)
                last = inspect(raw, tokenizer, key, body, expected, last, direct=direct)
                report["checks"].append(last)
                save(out / "receipt.json", report)
        record_replay(out, dispatch, report, offset)
    print(validate(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--direct-symbols", action="store_true",
                        help="Ask for the element symbol directly with the same tools and tool_choice=none.")
    args = parser.parse_args()
    run(args.output, direct=args.direct_symbols)
