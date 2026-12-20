"""Opt-in response diagnostics for Mini. No retries, tool dispatch or admission."""

import argparse
import re
import sys
from pathlib import Path
from unittest.mock import patch

from vllm_cdna2 import serve
from vllm_cdna2.io import digest, save
from vllm_cdna2.models.inkling2_mini.mini_frames import END, EOS, MODEL, TEXT, summary

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.helpers.mini_cases import ANSWERS, candidate, fixtures
from tests.helpers.mini_probe import HISTORY, LOCKS, installed, need

# Keep the input bytes fixed when testing additional output capacity.
LIMITS = dict(zip(ANSWERS, (320, 192), strict=True))


def requests():
    original = fixtures()
    for key in ANSWERS:
        yield key, "headroom", dict(original[key], max_tokens=LIMITS[key])
    for key in (*ANSWERS, *(k for k in original if k.endswith("/none") and k not in ANSWERS)):
        yield key, "answer-first", candidate(original[key], "answer-first")


def check_input(key, arm, body, prompt):
    lock = LOCKS[key + "/original"]
    if arm == "answer-first":
        need(prompt[-2:] == [MODEL, TEXT] and body["max_tokens"] == lock["budget"], "answer header")
        prefix = prompt[:-2]
        need(body == candidate(fixtures()[key], arm), "changed continuation")
    else:
        need(arm == "headroom" and key in LIMITS and body["max_tokens"] == LIMITS[key], "wrong limit")
        need(digest(dict(body, max_tokens=lock["budget"])) == lock["request"], "changed request")
        prefix = prompt
    need(digest(prefix) == lock["prompt"] and len(prefix) == lock["count"], "changed input")
    return lock


def inspect(key, arm, body, raw, tokenizer):
    from jsonschema.exceptions import ValidationError

    from tests.helpers.inkling_api_contract import tool_choice

    prompt = raw["prompt_token_ids"]
    lock = check_input(key, arm, body, prompt)
    (choice,) = raw["choices"]
    ids = choice["token_ids"]
    usage = raw["usage"]
    need(
        len(prompt) == usage["prompt_tokens"]
        and 0 < len(ids) == usage["completion_tokens"] <= body["max_tokens"],
        "accounting",
    )
    sp = installed(body, tokenizer, prompt)
    direct = arm == "answer-first"
    need(
        sp["max_tokens"] == body["max_tokens"]
        and sp["reasoning_effort"] == body["reasoning_effort"]
        and sp["continued"] is direct
        and not sp["declaration"],
        "sampling",
    )
    # Prompt framing is part of the parser input only, never the output count or digest.
    framed = dict(raw, choices=[dict(choice, token_ids=prompt[-2:] + ids)]) if direct else raw
    frame = summary(framed)
    valid = False
    try:
        tool_choice(framed, tokenizer, "none")
    except (AssertionError, ValueError, ValidationError):
        pass
    else:
        valid = (
            ids[-2:] == [END, EOS]
            and not frame["malformed"]
            and frame["reasoning_agrees"] is True
            and frame["state"] == "ended"
        )
    if direct:
        valid = (
            valid
            and not frame["thinking_blocks"]
            and not frame["reasoning_count"]
            and not choice["message"].get("reasoning")
            and not choice["message"].get("reasoning_content")
            and all(0 <= value < 199998 for value in ids[:-2])
        )
    if key == "tool/none":
        # The native none contract requires visible output and zero tool calls.
        # Check for the symbol separately without exporting any of the prose.
        symbol = bool(re.search(r"\bHe\b", choice["message"].get("content") or ""))
        correct = None
    else:
        group, index = key.split("/")[0].split("-")
        with patch.object(serve, "call", return_value=raw):
            (row,) = serve.application(group, only=int(index), effort="none", max_tokens=body["max_tokens"])
        correct = row["verdict"] == "pass"
        symbol = None
    return dict(
        case=key,
        arm=arm,
        prompt_sha256=digest(prompt),
        request_sha256=digest(body),
        prompt_tokens=len(prompt),
        max_tokens=body["max_tokens"],
        generated=len(ids),
        generated_sha256=digest(ids),
        token_match=None if direct else digest(ids[: lock["budget"]]) == HISTORY[key],
        complete=valid,
        passed=correct,
        symbol=symbol,
        raw_finish=frame["raw_finish"],
        visible_chars=frame["visible_chars"],
        reasoning_count=frame["reasoning_count"],
        eos=frame["eos"],
        raw_calls=frame["raw_calls"],
        parsed_calls=frame["parsed_calls"],
        malformed=frame["malformed"],
    )


def validate(receipt):
    """Validate measurement integrity. A failed answer remains useful evidence."""
    need(receipt["diagnostic"] is True, "wrong report")
    for row, (key, arm, body) in zip(receipt["checks"], requests(), strict=True):
        need(
            (row["case"], row["arm"], row["request_sha256"], row["max_tokens"])
            == (key, arm, digest(body), body["max_tokens"]),
            "request mismatch",
        )
        need(0 < row["generated"] <= body["max_tokens"], "budget")
        if row["complete"]:
            need(
                row["raw_finish"] == "stop"
                and row["eos"]
                and not row["malformed"]
                and row["visible_chars"]
                and row["raw_calls"] == row["parsed_calls"] == 0
                and (arm != "answer-first" or row["reasoning_count"] == 0),
                "false completion",
            )
    return dict(
        diagnostic=True,
        count=len(receipt["checks"]),
        failures=sum(
            not r["complete"] or r["passed"] is False or r["token_match"] is False for r in receipt["checks"]
        ),
    )


def run(out, mode, cache):
    from tests.helpers.inkling_api_preflight import _tokenizer
    from vllm_cdna2.catalog import MINI, model_shape, models

    tokenizer = _tokenizer("/model")
    trial = dict(
        runtime="plugin",
        checkpoint="/model",
        shape=model_shape(models()[MINI]),
        tp=1,
        prefix_cache=cache,
        api_validation=True,
        mode=mode,
    )
    out.mkdir()
    receipt = dict(diagnostic=True, mode=mode, prefix_cache=cache, checks=[])
    with serve.serving(trial, out) as dispatch:
        info = serve.call("/server_info?config_format=json")["vllm_config"]
        need(
            dispatch["method"] == "none"
            and len(dispatch["workers"]) == 1
            and info["parallel_config"]["world_size"] == 1
            and info["cache_config"]["enable_prefix_caching"] is cache,
            "ordinary worker",
        )
        log = out / "logs/server.log"
        offset = log.stat().st_size
        for key, arm, body in requests():
            raw = serve.call("/v1/chat/completions", body, timeout=300)
            save(out / "private" / (key.replace("/", "-") + "-" + arm + ".json"), raw)
            receipt["checks"].append(inspect(key, arm, body, raw, tokenizer))
            save(out / "receipt.json", receipt)
        if mode == "decode-graph":
            counts = serve.graph_counts(log.read_bytes()[offset:].decode(errors="replace"))
            dispatch.update(full_graph_counts=counts, graph_replay_verified=counts.get("1", 0) >= 2)
            save(out / "dispatch.json", dispatch)
            need(dispatch["graph_replay_verified"], "no full replay")
    print(validate(receipt))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["eager", "decode-graph"])
    parser.add_argument("cache", type=int, choices=[0, 1])
    options = parser.parse_args()
    target = Path("/results") / f"mini-tp1-cache{options.cache}-response-{options.mode}"
    run(target, options.mode, bool(options.cache))
