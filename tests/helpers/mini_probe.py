"""Guest-only diagnostic executed by the protected runner. No tool dispatch."""

import argparse
import math
import re
import sys
import time
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.helpers.mini_cases import ANSWERS, ARMS, CONTROLS, MARKERS, candidate, difference, fixtures
from vllm_cdna2 import serve
from vllm_cdna2.catalog import MINI, model_shape, models
from vllm_cdna2.io import digest, read, save
from vllm_cdna2.models.inkling2_mini.mini_frames import END, EOS, MODEL, TEXT, THINK, summary

LOCKS = read(Path(__file__).with_name("mini_locks.json"))
HISTORY = dict(
    zip(
        CONTROLS,
        (
            "3d55920e9ce94fef5f42e1476490a85435bc8261f500d10e6a2d058273f34708",
            "2fafb57b2a0ba6355f24f229714ce85610302bc06d52fbc341f3e05255599187",
            "c2ac541e0e2611e757ec06d402f4cfe64c54f91b1bbce5627b8c144e7e19726d",
            "9e5215d45d14601694d5cd1754bbbcd1778bd120e6b2be816eae5d76a912cd36",
            "1b8a524e5ea018810e7862ac16d112c253be84d22f41230ed013ab699ab501a0",
        ),
        strict=True,
    )
)
SCORES = [MODEL, THINK, TEXT, END, EOS]
DIRECTORY = "mini-tp1-cache0-reasoning"
# Preserve both original output limits. Vary only the per-block thinking allowance.
THINKING = {"screening-5/none": (192, 224, 128, 64, 0), "tool/none": (64, 32, 16, 0)}


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def marker_scores(choice):
    """Only marker margins and within-subset ranks. Never emit token strings."""
    entries = choice["logprobs"]["content"]
    ids = choice["token_ids"]
    need(len(entries) == len(ids), "incomplete scores")
    result = []
    for i in range(max(0, len(ids) - 8), len(ids)):
        step = entries[i]
        need(step["token"] == f"token_id:{ids[i]}", "unaligned scores")
        values = {p["token"]: p["logprob"] for p in step["top_logprobs"]}
        for marker in SCORES:
            score = values[f"token_id:{marker}"]
            gap = step["logprob"] - score
            need(math.isfinite(gap) and score > -9999 and gap >= -1e-5, "invalid logprob")
            result.append(
                dict(
                    position=i,
                    marker=MARKERS[marker],
                    gap=gap,
                    subset_rank=1 + sum(values[f"token_id:{m}"] > score for m in SCORES),
                )
            )
    return result


def installed(body, tokenizer, ids):
    """Reconstruct with installed classes. Compare with actual HTTP input IDs."""
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.renderers.inkling import InklingRenderer, _HfBackedTmlTokenizer

    from tests.helpers.inkling_api_preflight import _parser

    req = ChatCompletionRequest.model_validate(deepcopy(body))
    params = req.build_chat_params(None, "auto").with_defaults(
        {"tools": [tool.model_dump() for tool in req.tools]} if req.tools else {}
    )
    r = InklingRenderer.__new__(InklingRenderer)
    r._is_inkling2 = True
    r._inkling_tokenizer = _HfBackedTmlTokenizer(tokenizer, split_special_tokens=True)
    expected = r._render(req.messages, params)
    need(ids == expected, "HTTP vs installed renderer")
    parser = _parser(tokenizer)
    parser.set_prompt_token_ids(ids)
    req = parser.adjust_request(req)
    sp = req.to_sampling_params(body["max_tokens"], {"temperature": 1.0})
    sp.update_from_generation_config({"eos_token_id": EOS}, tokenizer.eos_token_id)
    need(
        sp.eos_token_id == EOS
        and sp.temperature == 0
        and not sp.ignore_eos
        and not sp.stop
        and not sp.stop_token_ids
        and not sp.skip_special_tokens
        and sp.thinking_token_budget == body.get("thinking_token_budget")
        and sp.min_tokens == 0
        and sp.structured_outputs is None
        and sp.seed == body.get("seed")
        and tokenizer.eos_token_id == EOS,
        "sampling drift",
    )
    kw = params.chat_template_kwargs
    return dict(
        temperature=sp.temperature,
        seed=sp.seed,
        max_tokens=sp.max_tokens,
        eos_id=sp.eos_token_id,
        ignore_eos=sp.ignore_eos,
        stop_token_ids=sp.stop_token_ids,
        stop=sp.stop,
        min_tokens=sp.min_tokens,
        skip_special_tokens=sp.skip_special_tokens,
        thinking_token_budget=sp.thinking_token_budget,
        reasoning_effort=kw["reasoning_effort"],
        enable_thinking=kw.get("enable_thinking"),
        declaration=200024 in ids,
        continued=kw.get("continue_final_message", False),
    )


def completion(key, body, raw, tokenizer):
    from jsonschema.exceptions import ValidationError

    from tests.helpers.inkling_api_contract import tool_choice

    frame = summary(raw)
    try:
        tool_choice(raw, tokenizer, "named" if key == "tool/named" else "none")
    except (AssertionError, ValueError, ValidationError):
        return False
    if not frame["eos"] or frame["malformed"] or frame["reasoning_agrees"] is not True:
        return False
    if key.startswith("screening-"):
        with patch.object(serve, "call", return_value=raw):
            (row,) = serve.application(only=int(key.split("/")[0][-1]), effort=body["reasoning_effort"])
        return row["verdict"] == "pass"
    return True


def analyze(key, arm, body, raw, tokenizer):
    lock = LOCKS[key + "/" + arm]
    prompt = raw["prompt_token_ids"]
    (choice,) = raw["choices"]
    ids, usage = choice["token_ids"], raw["usage"]
    need(
        digest(body) == lock["request"]
        and digest(prompt) == lock["prompt"]
        and len(prompt) == usage["prompt_tokens"] == lock["count"]
        and 0 < len(ids) == usage["completion_tokens"] <= lock["budget"] == body["max_tokens"],
        "request, rendering or accounting mismatch",
    )
    # In a continuation the header belongs to the INPUT. Validate the combined
    # frame separately. Output hashes, accounting and marker offsets stay raw.
    combined = raw
    if arm == "answer-first":
        need(prompt[-2:] == [MODEL, TEXT], "continuation header")
        combined = dict(raw, choices=[dict(choice, token_ids=prompt[-2:] + ids)])
    frame = summary(combined)
    complete = completion(key, body, combined, tokenizer)
    return dict(
        case=key,
        arm=arm,
        request_sha256=digest(body),
        prompt_sha256=digest(prompt),
        prompt_tokens=len(prompt),
        generated=len(ids),
        generated_sha256=digest(ids),
        original_match=digest(ids) == HISTORY[key],
        complete=complete,
        raw_finish=choice["finish_reason"],
        eos=ids[-1] == EOS,
        state=frame["state"],
        visible_chars=frame["visible_chars"],
        reasoning_count=frame["reasoning_count"],
        reasoning_agrees=frame["reasoning_agrees"],
        parsed_calls=frame["parsed_calls"],
        raw_calls=frame["raw_calls"],
        malformed=frame["malformed"],
        markers=[[i, MARKERS[x]] for i, x in enumerate(ids) if x in MARKERS],
    )


def verify(data, arms, scores):
    """Candidate results have no admission authority. Never certify a censored frame."""
    need(data["diagnostic"] is True, "wrong receipt")
    rows = data["checks"]
    expected = [(k, "original") for k in CONTROLS]
    expected += [(k, arm) for arm in arms for k in ANSWERS]
    need([(r["case"], r["arm"]) for r in rows] == expected, "missing or reordered diagnostic")
    for row in rows:
        k, a = row["case"], row["arm"]
        lock = LOCKS[k + "/" + a]
        sp = row["sampling"]
        need(
            row["request_sha256"] == lock["request"]
            and row["prompt_sha256"] == lock["prompt"]
            and row["prompt_tokens"] == lock["count"]
            and 0 < row["generated"] <= lock["budget"]
            and sp["max_tokens"] == lock["budget"]
            and sp["eos_id"] == EOS
            and sp["temperature"] == 0
            and sp["min_tokens"] == 0
            and not sp["stop"]
            and not sp["stop_token_ids"]
            and sp["ignore_eos"] is False
            and sp["skip_special_tokens"] is False
            and sp["thinking_token_budget"] is None
            and sp["reasoning_effort"]
            == ("minimal" if a == "minimal" else "none" if k == ANSWERS[0] else "low")
            and sp["enable_thinking"] is (sp["reasoning_effort"] != "none")
            and sp["continued"] is (a == "answer-first")
            and sp["declaration"] is (k == "tool/named")
            and sp["seed"] == (7 if k.startswith("screening") else None),
            "settings",
        )
        if a != "original":
            need("difference" in row and "prompt_difference" in row, "missing comparison")
        if row["complete"]:
            need(
                row["raw_finish"] == "stop"
                and row["eos"]
                and not row["malformed"]
                and row["markers"][-2:] == [[row["generated"] - 2, "end"], [row["generated"] - 1, "eos"]]
                and row["reasoning_agrees"] is True
                and row["state"] == "ended"
                and row["raw_calls"] == row["parsed_calls"] == int(k == "tool/named")
                and (k == "tool/named" or row["visible_chars"] > 0),
                "false completion",
            )
    if scores:
        need(len(data["scores"]) == 2, "score coverage")
        requests = fixtures()
        for key, score, original in zip(ANSWERS, data["scores"], rows):
            expected_body = dict(
                requests[key], logprobs=True, logprob_token_ids=SCORES, return_tokens_as_token_ids=True
            )
            need(
                score["request_sha256"] == digest(expected_body)
                and score["case"] == key
                and score["generated_sha256"] == original["generated_sha256"]
                and len(score["markers"]) == min(8, original["generated"]) * len(SCORES),
                "score replay",
            )
            expected = [
                (i, MARKERS[m])
                for i in range(max(0, original["generated"] - 8), original["generated"])
                for m in SCORES
            ]
            need(
                [(x["position"], x["marker"]) for x in score["markers"]] == expected
                and all(
                    math.isfinite(x["gap"]) and x["gap"] >= -1e-5 and 1 <= x["subset_rank"] <= len(SCORES)
                    for x in score["markers"]
                ),
                "invalid score receipt",
            )
    need(all(r["complete"] is True for r in rows[: len(CONTROLS)]), "original controls failed")
    return dict(count=len(rows), diagnostic=True)


def cutoff_request(prompt, ids):
    """Recompute the last eight decisions, then observe at most 128 more.

    This is a separate, raw completion. It cannot repair a chat response or
    count towards the original verdict. Do not insert another role or BOS.
    """
    need(len(ids) >= 8 and EOS not in ids, "expected an unterminated prefix")
    return dict(
        model=serve.MODEL,
        prompt=prompt + ids[:-8],
        temperature=0,
        seed=7,
        max_tokens=136,
        add_special_tokens=False,
        return_token_ids=True,
        skip_special_tokens=False,
    )


def cutoff_summary(key, prompt, ids, raw):
    lock = LOCKS[key + "/original"]
    need(digest(prompt) == lock["prompt"] and len(ids) == lock["budget"], "wrong cutoff")
    body = cutoff_request(prompt, ids)
    (choice,) = raw["choices"]
    replay = choice["token_ids"]
    need(
        choice["prompt_token_ids"] == body["prompt"]
        and raw["usage"]["prompt_tokens"] == len(body["prompt"])
        and 0 < len(replay) == raw["usage"]["completion_tokens"] <= body["max_tokens"]
        and EOS not in replay[:-1]
        and (
            choice["finish_reason"] == "stop"
            if replay[-1] == EOS
            else choice["finish_reason"] == "length" and len(replay) == body["max_tokens"]
        ),
        "invalid cutoff replay",
    )
    match = ids[-8:] == replay[:8]
    return dict(
        case=key,
        diagnostic=True,
        request_sha256=digest(body),
        original_sha256=digest(ids),
        generated_sha256=digest(replay),
        token_match=match,
        difference=difference(ids[-8:], replay[:8]),
        generated=len(replay),
        raw_finish=choice["finish_reason"],
        # Report markers relative to the original boundary only when
        # that boundary was reproduced. Never export payload IDs.
        markers=[[i, MARKERS[t]] for i, t in enumerate(replay[8:]) if t in MARKERS] if match else None,
    )


def budget_requests():
    bodies = fixtures()
    for key, caps in THINKING.items():
        for cap in caps:
            yield key, dict(bodies[key], thinking_token_budget=cap)


def budget_row(key, body, raw, original):
    """Measure the intervention and any reopening without decoding a reasoning span."""
    lock = LOCKS[key + "/original"]
    cap = body["thinking_token_budget"]
    need(
        type(cap) is int
        and cap in THINKING[key]
        and digest({k: v for k, v in body.items() if k != "thinking_token_budget"}) == lock["request"],
        "changed budget request",
    )
    prompt = raw["prompt_token_ids"]
    (choice,) = raw["choices"]
    ids, usage = choice["token_ids"], raw["usage"]
    need(
        digest(prompt) == lock["prompt"]
        and len(prompt) == usage["prompt_tokens"] == lock["count"]
        and 0 < len(ids) == usage["completion_tokens"] <= lock["budget"]
        and (choice["finish_reason"] != "length" or len(ids) == lock["budget"]),
        "changed prompt or inconsistent budget accounting",
    )
    # vLLM 0.35 forces END after the most recent THINK marker. The model can
    # subsequently open a new block. Total reasoning may therefore exceed cap.
    spans = []
    in_block = False
    for token in ids:
        if token == THINK:
            spans.append(0)
            in_block = True
        elif token in (END, EOS):
            in_block = False
        elif in_block:
            spans[-1] += 1
    frame = summary(raw)
    # Locate the first point where the original would exceed this allowance.
    boundary = None
    for i, token in enumerate(original):
        if token == THINK and i + 1 + cap < len(original):
            if not any(t in (END, EOS) for t in original[i + 1 : i + 2 + cap]):
                boundary = i + 1 + cap
                break
    text = choice["message"].get("content") or ""
    return dict(
        case=key,
        diagnostic=True,
        thinking_token_budget=cap,
        request_sha256=digest(body),
        prompt_sha256=digest(prompt),
        prompt_tokens=len(prompt),
        max_tokens=lock["budget"],
        original_sha256=digest(original),
        boundary=boundary,
        token_match=ids == original if boundary is None else ids[:boundary] == original[:boundary],
        ended_at_budget=None if boundary is None else ids[boundary : boundary + 1] == [END],
        longest_block=max(spans, default=0),
        reopened=len(spans) > 1,
        symbol=bool(re.search(r"\bHe\b", text)) if key == "tool/none" else None,
        **frame,
    )


def verify_budgets(directory, data):
    """Rebuild all measurements from private evidence. Never substitute for verify()."""
    root = directory / "private"
    for row, (key, body) in zip(data["budgets"], budget_requests(), strict=True):
        prefix = key.replace("/", "-")
        cap = body["thinking_token_budget"]
        original = read(root / f"{prefix}-original.json")
        raw = read(root / f"{prefix}-budget-{cap}.json")
        need(original["prompt_token_ids"] == raw["prompt_token_ids"], "different input for budget test")
        expected = budget_row(key, body, raw, original["choices"][0]["token_ids"])
        need(
            all(row[k] == v for k, v in expected.items())
            and math.isfinite(row["elapsed"])
            and row["elapsed"] > 0,
            "budget evidence changed",
        )
        if row["complete"]:
            need(
                row["raw_finish"] == "stop"
                and row["eos"]
                and not row["malformed"]
                and row["visible_chars"] > 0
                and row["reasoning_agrees"] is True
                and row["raw_calls"] == row["parsed_calls"] == 0,
                "invalid budget completion",
            )


def graph_replays(directory, offset):
    """Only count live ordinary FULL replays after launch and before server shutdown."""
    end = (directory / "logs/server.log").stat().st_size
    save(directory / "private/replay-window.json", [offset, end])
    return checked_counts(directory)


def checked_counts(directory):
    start, end = read(directory / "private/replay-window.json")
    log = (directory / "logs/server.log").read_bytes()
    need(type(start) is type(end) is int and 0 <= start < end <= len(log), "invalid graph log window")
    counts = serve.graph_counts(log[start:end].decode(errors="replace"))
    need(counts.get("1", 0) >= 2, "missing ordinary graph replay")
    return counts


def check_mode(data, mode, directory=None):
    need(
        mode in ("eager", "decode-graph")
        and data.get("mode", "eager") == mode
        and data.get("prefix_cache", False) is False,
        "wrong reasoning profile",
    )
    if mode == "eager":
        need(
            not data.get("full_graph_counts") and data.get("graph_replay_verified", False) is False,
            "unexpected graph evidence",
        )
    if mode == "decode-graph":
        counts = data.get("full_graph_counts", {})
        need(
            data.get("prefix_cache") is False
            and data.get("graph_replay_verified") is True
            and isinstance(counts, dict)
            and type(counts.get("1")) is int
            and counts["1"] >= 2,
            "missing ordinary graph replay",
        )
        if directory is not None:
            dispatch = read(directory / "dispatch.json")
            need(
                dispatch["mode_requested"] == mode
                and dispatch["graph_replay_verified"] is True
                and dispatch["full_graph_counts"] == counts == checked_counts(directory),
                "changed graph replay evidence",
            )


def probe(out, arms, scores, cutoffs=False, budgets=False, *, decode_graph=False):
    from tests.helpers.inkling_api_preflight import _tokenizer

    need(not decode_graph or (budgets and not arms and not scores and not cutoffs), "wrong graph probe")
    bodies = fixtures()
    trial = dict(
        runtime="plugin",
        checkpoint="/model",
        shape=model_shape(models()[MINI]),
        tp=1,
        prefix_cache=False,
        api_validation=True,
        mode="decode-graph" if decode_graph else "eager",
    )
    results = dict(diagnostic=True, checks=[], scores=[])
    if decode_graph:
        results.update(mode=trial["mode"], prefix_cache=False)
    path = out / "receipt.json"
    tokens = {}
    tokenizer = _tokenizer("/model")
    with serve.serving(trial, out) as dispatch:
        info = serve.call("/server_info?config_format=json")["vllm_config"]
        need(
            dispatch["method"] == "none"
            and len(dispatch["workers"]) == 1
            and info["parallel_config"]["world_size"] == 1
            and not info["cache_config"]["enable_prefix_caching"],
            "ordinary worker",
        )
        save(out / "private/server-info.json", info)
        if decode_graph:
            offset = (out / "logs/server.log").stat().st_size

        def send(key, arm):
            body = bodies[key] if arm == "original" else candidate(bodies[key], arm)
            lock = LOCKS[key + "/" + arm]
            need(digest(body) == lock["request"], "request changed")
            raw = serve.call("/v1/chat/completions", body, timeout=300)
            save(out / "private" / (key.replace("/", "-") + "-" + arm + ".json"), raw)
            row = analyze(key, arm, body, raw, tokenizer)
            prompt, ids = raw["prompt_token_ids"], raw["choices"][0]["token_ids"]
            row["sampling"] = installed(body, tokenizer, prompt)
            if arm == "original":
                tokens[key] = (prompt, ids)
            else:
                row["prompt_difference"] = difference(tokens[key][0], prompt)
                row["difference"] = difference(tokens[key][1], ids)
            results["checks"].append(row)
            save(path, results)

        def replay_scores():
            for key in ANSWERS:
                body = dict(
                    bodies[key], logprobs=True, logprob_token_ids=SCORES, return_tokens_as_token_ids=True
                )
                raw = serve.call("/v1/chat/completions", body, timeout=300)
                save(out / "private" / (key.replace("/", "-") + "-scores.json"), raw)
                (x,) = raw["choices"]
                need((raw["prompt_token_ids"], x["token_ids"]) == tokens[key], "score replay changed IDs")
                results["scores"].append(
                    dict(
                        case=key,
                        request_sha256=digest(body),
                        generated_sha256=digest(x["token_ids"]),
                        markers=marker_scores(x),
                    )
                )
                save(path, results)

        for key in ANSWERS:
            send(key, "original")
        if scores and not cutoffs:
            replay_scores()
        for arm in arms:
            for key in ANSWERS:
                send(key, arm)
        for key in CONTROLS[2:]:
            send(key, "original")
        results["checks"].sort(key=lambda r: r["arm"] != "original")
        results["low_difference"] = difference(tokens[ANSWERS[0]][1], tokens[CONTROLS[2]][1])
        save(path, results)
        if budgets:
            results["budgets"] = []
            for key, body in budget_requests():
                cap = body["thinking_token_budget"]
                start = time.monotonic()
                raw = serve.call("/v1/chat/completions", body, timeout=300)
                elapsed = time.monotonic() - start
                save(out / "private" / (key.replace("/", "-") + f"-budget-{cap}.json"), raw)
                row = budget_row(key, body, raw, tokens[key][1])
                installed(body, tokenizer, raw["prompt_token_ids"])
                row.update(elapsed=elapsed, complete=completion(key, body, raw, tokenizer))
                results["budgets"].append(row)
                save(path, results)
            verify_budgets(out, results)
        # Persist the original controls before trying optional API features.
        if cutoffs:
            results["cutoffs"] = []
            for row in results["checks"][: len(ANSWERS)]:
                if row["raw_finish"] != "length" or row["eos"]:
                    continue
                key = row["case"]
                prompt, ids = tokens[key]
                raw = serve.call("/v1/completions", cutoff_request(prompt, ids), timeout=300)
                save(out / "private" / (key.replace("/", "-") + "-cutoff.json"), raw)
                results["cutoffs"].append(cutoff_summary(key, prompt, ids, raw))
                save(path, results)
            if scores:
                replay_scores()
        if decode_graph:
            counts = graph_replays(out, offset)
            for record in (dispatch, results):
                record.update(full_graph_counts=counts, graph_replay_verified=True)
            save(out / "dispatch.json", dispatch)
            save(path, results)
    # Returning zero indicates measurement completed. Supervisor judges eligibility.
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, action="append", default=[])
    parser.add_argument("--scores", action="store_true")
    parser.add_argument("--cutoffs", action="store_true")
    parser.add_argument("--thinking-budgets", action="store_true")
    parser.add_argument("--decode-graph", action="store_true")
    args = parser.parse_args()
    target = Path("/results") / DIRECTORY
    target.mkdir()
    probe(target, args.arm, args.scores, args.cutoffs, args.thinking_budgets, decode_graph=args.decode_graph)
