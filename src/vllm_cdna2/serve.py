"""Loopback Mini probes used inside the pinned container."""

import concurrent.futures
import json
import math
import os
import re
import signal
import socket
import subprocess
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

from vllm_cdna2.catalog import DATA, MINI, models
from vllm_cdna2.io import append, digest, read, rows, save, save_rows
from vllm_cdna2.isolation import GEOMETRIES, GREEDY_TOKENS, greedy_checks, inputs, matrix, seeds
from vllm_cdna2.kernels.common.reference.numerics import visits
from vllm_cdna2.models.inkling2.precision import expert_formats
from vllm_cdna2.models.inkling2_mini import mini_profiles
from vllm_cdna2.oracle import validate
from vllm_cdna2.speculation import method, spec_args

ADDRESS = "http://127.0.0.1:18080"
MODEL = "mini-campaign"
CURVE_CONCURRENCY = (1, 2, 4, 16)


def call(path, data=None, timeout=120):
    request = urllib.request.Request(
        ADDRESS + path,
        json.dumps(data).encode() if data is not None else None,
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as stream:
        payload = stream.read()
        return json.loads(payload) if payload else None


def prompt_tokens(text):
    ids = call("/tokenize", {"model": MODEL, "prompt": text, "add_special_tokens": False})["tokens"]
    if not ids or any(type(token) is not int for token in ids):
        raise ValueError("Tokenization returned no token IDs")
    return ids


def stream_request(tokens, length, case_id, *, progress=None, deadline=None, timeout=150, report_cache=False):
    data = {
        "model": MODEL,
        "prompt": tokens,
        "max_tokens": length,
        "temperature": 0,
        "seed": 7,
        "ignore_eos": True,
        "stream": True,
        "add_special_tokens": False,
        "stream_options": {"include_usage": True},
        "return_token_ids": True,
    }
    request = urllib.request.Request(
        ADDRESS + "/v1/completions", json.dumps(data).encode(), {"Content-Type": "application/json"}
    )
    start = time.perf_counter()
    first = last = None
    observed = []
    usage = finish = None
    done = False
    prompt_match = False
    token_events = 0
    first_event_tokens = 0
    event_times = []
    with urllib.request.urlopen(
        request, timeout=timeout if deadline is None else min(15, timeout)
    ) as response:
        for line in response:
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError("Stream deadline")
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                done = True
                break
            chunk = json.loads(payload)
            if chunk.get("error"):
                raise ValueError(str(chunk["error"]))
            for choice in chunk.get("choices", []):
                ids = choice.get("token_ids") or []
                if finish or choice.get("index") != 0 or any(type(i) is not int or i < 0 for i in ids):
                    raise ValueError("Invalid streaming choice or token ID")
                if choice.get("prompt_token_ids") is not None:
                    if choice["prompt_token_ids"] != tokens:
                        raise ValueError("Prompt token sequence changed")
                    prompt_match = True
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
                if ids:
                    if token_events == 0:
                        first_event_tokens = len(ids)
                    token_events += 1
                    last = time.perf_counter()
                    first = last if first is None else first
                    observed.extend(ids)
                    if progress is not None:
                        event_times.append(last)
                        progress(len(observed))
            if chunk.get("usage"):
                usage = chunk["usage"]
    end = time.perf_counter()
    trusted_count = (
        done
        and prompt_match
        and finish == "length"
        and usage
        and usage.get("completion_tokens") == len(observed)
        and usage.get("prompt_tokens") == len(tokens)
    )
    cache = {}
    if report_cache:
        hits = ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
        if type(hits) is not int or not 0 <= hits < len(tokens):
            raise ValueError("Missing or invalid prefix-cache accounting")
        cache["cached_tokens"] = hits
    return {
        **cache,
        **({"event_times": event_times} if progress else {}),
        "prompt_id": case_id,
        "start": start,
        "end": end,
        "input_tokens": len(tokens),
        "output_tokens": len(observed),
        "finish_reason": finish,
        "token_events": token_events,
        "first_event_tokens": first_event_tokens,
        "first": first,
        "last": last,
        "done": done,
        "output_token_ids": observed,
        "prompt_token_ids": tokens,
        "status": "pass" if trusted_count and len(observed) == length else "failed",
        "error": None if trusted_count and len(observed) == length else "length or token accounting mismatch",
        "ttft_s": first - start if first is not None else None,
        "tpot_s": (last - first) / (len(observed) - 1) if len(observed) > 1 and token_events > 1 else None,
    }


def forced_logprobs(value):
    ids, entries = value["prompt_token_ids"], value["prompt_logprobs"]
    if len(ids) < 2 or len(entries) != len(ids) or entries[0] is not None:
        raise ValueError("Missing or misaligned target positions")
    scores = []
    for token, entry in zip(ids[1:], entries[1:], strict=True):
        if not entry or str(token) not in entry:
            raise ValueError("Missing target token score")
        score = float(entry[str(token)]["logprob"])
        if not math.isfinite(score) or score > 0:
            raise ValueError("Invalid target logprob")
        scores.append(score)
    return scores


def greedy_batch(prompts, *, max_tokens=GREEDY_TOKENS):
    result = call(
        "/v1/completions",
        {
            "model": MODEL,
            "prompt": prompts,
            "max_tokens": max_tokens,
            "temperature": 0,
            "seed": 7,
            "ignore_eos": True,
            "stream": False,
            "return_token_ids": True,
            "add_special_tokens": False,
            "logprobs": 1,
        },
    )
    choices = sorted(result["choices"], key=lambda choice: choice["index"])
    outputs = []
    for index, (prompt, choice) in enumerate(zip(prompts, choices, strict=True)):
        ids = choice["token_ids"]
        scores = choice["logprobs"]["token_logprobs"]
        if (
            choice["index"] != index
            or choice["prompt_token_ids"] != prompt
            or choice["finish_reason"] != "length"
            or len(ids) != max_tokens
            or any(type(token) is not int or token < 0 for token in ids)
            or len(scores) != len(ids)
            or any(type(s) not in (int, float) or not math.isfinite(s) or s > 0 for s in scores)
        ):
            raise ValueError("Incomplete or mismatched greedy isolation response")
        outputs.append({"prompt_token_ids": prompt, "token_ids": ids, "logprobs": scores})
    return outputs


def teacher(prompts, *, details=False):
    result = call(
        "/v1/completions",
        {
            "model": MODEL,
            "prompt": prompts,
            "max_tokens": 1,
            "temperature": 0,
            "seed": 7,
            "logprobs": 1,
            "prompt_logprobs": 8,
            "return_token_ids": True,
            "add_special_tokens": False,
            "return_tokens_as_token_ids": True,
        },
    )
    choices = sorted(result["choices"], key=lambda choice: choice["index"])
    out = []
    for i, (ids, choice) in enumerate(zip(prompts, choices, strict=True)):
        if choice["index"] != i or choice["prompt_token_ids"] != ids:
            raise ValueError("Teacher response changed prompt order or token IDs")
        scores = forced_logprobs(choice)
        if details:
            top = []
            for mapping in choice["prompt_logprobs"][1:]:
                candidates = sorted(
                    ((int(k), float(v["logprob"])) for k, v in mapping.items()),
                    key=lambda pair: (-pair[1], pair[0]),
                )[:8]
                if len(candidates) < 2 or any(not math.isfinite(p) or p > 0 for _, p in candidates):
                    raise ValueError("Missing or invalid top candidates")
                top.append(candidates)
            out.append((scores, top))
        else:
            out.append(scores)
    return out


def decode_consistency(output, prompt):
    """Retain the full decode comparison even when an early position fails."""
    (generated,) = greedy_batch([prompt])
    ids = generated["token_ids"]
    stream = stream_request(prompt, len(ids), "full-model")
    save(output / "result.json", {"generated": generated, "stream": stream})
    scores, top = teacher([prompt + ids], details=True)[0]
    checks = []
    for step, (token, score) in enumerate(zip(ids, generated["logprobs"], strict=True)):
        # The first prompt position has no score and was removed by teacher().
        i = len(prompt) + step - 1
        delta = abs(scores[i] - score)
        winner = top[i][0][0]
        checks.append(
            dict(
                position=step + 1,
                token=token,
                teacher_top=winner,
                teacher_logprob=scores[i],
                decode_logprob=score,
                difference=delta,
                passed=winner == token and delta < 0.02,
            )
        )
    result = {
        "generated": generated,
        "stream": stream,
        "checks": checks,
        "stream_match": stream["status"] == "pass" and stream["output_token_ids"] == ids,
        "max_difference": max(row["difference"] for row in checks),
    }
    save(output / "result.json", result)
    return result


def compare_oracle(path, revision, *, diagnostic=False):
    data = validate(read(path), allow_diagnostic=diagnostic)
    if data["revision"] != revision:
        raise ValueError("Wrong reference checkpoint")
    out = []
    for case in data["cases"]:
        refs, ids = case["target_logprobs"], case["token_ids"]
        actual, top = teacher([ids], details=True)[0]
        delta = [a - r for a, r in zip(actual, refs, strict=True)]
        max_diff = max(abs(x) for x in delta)
        nll = -math.fsum(actual) / len(actual)
        nll_delta = -math.fsum(delta) / len(actual)
        changes = [
            {"position": i, "margin": ref[0][1] - ref[1][1], "expected": ref[0][0], "observed": obs[0][0]}
            for i, (ref, obs) in enumerate(zip(case["top"], top, strict=True), 1)
            if ref[0][0] != obs[0][0]
        ]
        ok = max_diff <= 0.10 and nll_delta <= 0.01 and not any(c["margin"] > 0.10 for c in changes)
        out.append(
            {
                "stage": "independent_teacher_forcing",
                "case": case["id"],
                "reference_id": data["implementation"],
                "source_sha256": data["source_sha256"],
                "target_tokens": len(actual),
                "token_ids": ids,
                "top": top,
                "expected_top": case["top"],
                "top_margins": [r[0][1] - r[1][1] for r in case["top"]],
                "greedy_changes": changes,
                "first_divergence": changes[0] if changes else None,
                "expected": refs,
                "observed": actual,
                "mean_nll_delta": nll_delta,
                "nll": nll,
                "perplexity": math.exp(nll) if nll < 700 else None,
                "max_difference": max_diff,
                "verdict": "pass" if ok else "failed",
            }
        )
        if "greedy_token_ids" in case:
            expected = case["greedy_token_ids"]
            response = call(
                "/v1/completions",
                {
                    "model": MODEL,
                    "prompt": ids,
                    "max_tokens": len(expected),
                    "temperature": 0,
                    "seed": 7,
                    "return_token_ids": True,
                    "add_special_tokens": False,
                },
            )
            (choice,) = response["choices"]
            actual_ids = choice["token_ids"]
            if choice["prompt_token_ids"] != ids or not isinstance(actual_ids, list):
                raise ValueError("Mismatched greedy response")
            first = next((i for i, (a, b) in enumerate(zip(expected, actual_ids), 1) if a != b), None)
            if first is None and len(expected) != len(actual_ids):
                first = min(len(expected), len(actual_ids)) + 1
            out.append(
                {
                    "stage": "independent_greedy",
                    "case": case["id"],
                    "position": first,
                    "reference_id": data["implementation"],
                    "token_ids": ids,
                    "expected": expected,
                    "observed": actual_ids,
                    "verdict": "pass" if first is None else "failed",
                }
            )
    if diagnostic:
        for row in out:
            row["diagnostic"] = True
    return out


def application(group="screening", *, only=None, max_tokens=256, effort="low", diagnostics=None):
    records = []
    for index, case in enumerate(read(DATA / "prompts.json")[group]):
        if only is not None and index != only:
            continue
        messages = case.get("messages") or [
            {
                "role": "user",
                "content": case["prompt"].replace(
                    "{context}", "blue pebble " * case.get("context_repetitions", 0)
                ),
            }
        ]
        question = {
            "model": MODEL,
            "messages": messages,
            "temperature": 0,
            "seed": 7,
            "reasoning_effort": effort,
            "max_tokens": max_tokens,
            "return_token_ids": True,
        }
        result = call("/v1/chat/completions", question, timeout=max(180, max_tokens // 2))
        (choice,) = result["choices"]
        message = choice["message"]
        text = message.get("content") or ""
        ok = choice["finish_reason"] == "stop" and not message.get("tool_calls")
        ok = ok and not re.search(r"</?think>|<\|(?:analysis|reasoning)\|>", text, re.I)
        if "json" in case:
            try:
                ok = ok and json.loads(text.strip()) == case["json"]
            except ValueError:
                ok = False
        elif "exact" in case:
            ok = ok and text.strip() == case["exact"]
        else:
            ok = ok and bool(re.search(r"(?<!\w)" + re.escape(case["contains"]) + r"(?!\w)", text))
        usage = result.get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        reasoning = message.get("reasoning") or message.get("reasoning_content")
        ids = result.get("prompt_token_ids")
        generated = choice.get("token_ids")
        if diagnostics is not None and group == "screening" and index == 6 and effort == "low":
            from vllm_cdna2.models.inkling2_mini.mini_frames import summary

            save(diagnostics / "recall-private.json", result)
            save(diagnostics / "recall-frames.json", summary(result))
        records.append(
            {
                "prompt_sha256": digest(ids) if ids else None,
                "request_sha256": digest(question),
                "stop_policy": "model-eos",
                "stop_reason": choice.get("stop_reason"),
                "last_token": generated[-1] if generated else None,
                "generated_sha256": digest(generated) if generated else None,
                "tool_calls": bool(message.get("tool_calls")),
                "stage": "application",
                "case": f"{group}-{index}",
                "observed": text,
                "max_tokens": max_tokens,
                "reasoning_effort": effort,
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "reasoning_tokens": details.get("reasoning_tokens"),
                "reasoning_chars": len(reasoning) if isinstance(reasoning, str) else None,
                "finish_reason": choice["finish_reason"],
                "expected": case,
                "verdict": "pass" if ok else "failed",
            }
        )
    return records


def mini_cache_alignment(cache):
    """Use Mini's live hybrid hit boundary, independent of the replay response."""
    # The 0.35.0 frontend may only receive the effective full-attention
    # size from EngineCore. Mini's local and full groups must both align.
    reported = cache.get("cache_hit_alignment_tokens")
    if reported is not None:
        if type(reported) is not int or reported < 1:
            raise ValueError("Invalid prefix hit alignment")
        return reported
    local = cache["block_size"]
    full = cache.get("effective_attention_block_size")
    if any(type(n) is not int or n < 1 for n in (local, full)) or cache.get("prefix_match_unit") is not None:
        raise ValueError("Missing Mini hybrid prefix alignment evidence")
    return math.lcm(local, full)


def graph_counts(log):
    """Only stock runtime FULL statistics correspond to the full-graph replay branch."""
    counts = {}
    for raw, padded, extra, count in re.findall(
        r"\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(?:CUDAGraphMode\.)?FULL\s*\|\s*(\d+)\s*\|", log
    ):
        if int(padded) == int(raw) + int(extra) and int(count) > 0:
            counts[raw] = counts.get(raw, 0) + int(count)
    return counts


MINI_256K = mini_profiles.profile("256k-chat").max_model_len
MINI_CHAT_INPUT = mini_profiles.profile("256k-chat").input_tokens
MINI_CHAT_OUTPUT = 8192
MINI_CHAT_LEN = MINI_CHAT_INPUT + MINI_CHAT_OUTPUT
MINI_CHAT_INTERVALS = (16384, 8192, 4096)
MINI_1M = 1048576
MINI_SCAN_LENGTHS = (8192 + 128, 16384 + 128)
MINI_SCAN_BUDGETS = (512, 1024, 2048, 4096, 8192, 16384)


def serve_command(trial, *, max_model_len=4096, retention=0, response_policy=None):
    """Keep long-context diagnostics separate from ordinary 4K trial configs."""
    spec = spec_args(trial)
    native = trial.get("target_profile") == "mini-image-4096-16k"
    if type(max_model_len) is not int or max_model_len not in (
        16384 if native else 4096,
        MINI_256K,
        MINI_CHAT_LEN,
        MINI_1M,
        *MINI_SCAN_LENGTHS,
    ):
        raise ValueError("Unsupported Mini context length")
    if type(retention) is not int or retention < 0 or retention % 64:
        raise ValueError("Expected a nonnegative, block-aligned retention interval")
    if "target_profile" in trial:
        profile = trial["target_profile"]
        slots = 1 if native or profile == "mini-image-2048-4k" else 4
        if (
            profile not in ("mini-4k", "mini-image-4k", "mini-image-2048-4k", "mini-image-4096-16k")
            or max_model_len != (16384 if native else 4096)
            or retention
            or response_policy is not None
            or spec
            or trial.get("model", MINI) != MINI
            or trial.get("runtime") != "plugin"
            or type(trial.get("tp")) is not int
            or trial.get("tp") != 1
            or trial.get("prefix_cache") is not False
            or trial.get("mode") != "decode-graph"
            or trial.get("kv_cache_dtype", "auto") not in ("auto", "bfloat16")
            or trial.get("num_speculative_tokens", 0) != 0
            or type(trial.get("max_seqs", slots)) is not int
            or trial.get("max_seqs", slots) != slots
            or trial.get("chunk_budget", 512) != 512
        ):
            raise ValueError("Expected a Mini TP1 target-only profile")
        # Let the selected YAML own the multimodal limit, including text rollback.
        return [
            "vllm",
            "serve",
            str(trial.get("checkpoint", "/model")),
            "--config",
            f"configs/{profile}.yaml",
            "--served-model-name",
            MODEL,
            "--port",
            "18080",
        ]
    scan = max_model_len in MINI_SCAN_LENGTHS
    chat = max_model_len == MINI_CHAT_LEN
    expected_cache = not scan
    budget = trial.get("chunk_budget", 512)
    if max_model_len != 4096:
        if (
            spec
            or trial.get("model", MINI) != MINI
            or trial.get("runtime") != "plugin"
            or trial.get("tp") != 1
            or trial.get("prefix_cache") is not expected_cache
            or trial.get("mode") != "decode-graph"
            or trial.get("api_validation") is not True
            or type(budget) is not int
            or budget not in MINI_SCAN_BUDGETS
            or trial.get("kv_cache_dtype", "auto") not in ("auto", "bfloat16")
        ):
            raise ValueError("Expected the Mini TP1 BF16 diagnostic profile and a supported prefill budget")
        if scan and (retention or budget > max_model_len or trial.get("max_seqs") != 1):
            raise ValueError("Prefill scan requires one sequence, no retention and a fitting budget")
        if max_model_len == MINI_256K and (budget <= 512 or trial.get("max_seqs") != 1):
            raise ValueError("256K requires one sequence and an explicit tested prefill budget above 512")
        if chat:
            if (
                budget not in (1024, 2048, 4096, 8192)
                or retention not in MINI_CHAT_INTERVALS
                or type(trial.get("max_seqs")) is not int
                or trial["max_seqs"] != 1
            ):
                raise ValueError("Invalid Mini 256K chat scheduler or retention settings")
        elif retention and (max_model_len - 512 - 256) % retention:
            raise ValueError("History boundary falls between checkpoints")
    elif retention:
        raise ValueError("Periodic retention is restricted to the long-context diagnostic")
    return _serve_args(trial, spec, max_model_len, retention, response_policy)


def mini_dspark_command(sampler, length, *, bundled=False, tp=1):
    """Preserve the benchmark mount unless the 4K snapshot profile is requested."""
    from vllm_cdna2.models.inkling2_mini.mini_kv_dspark import SAMPLERS, WIDTHS

    if sampler not in SAMPLERS or type(length) is not int or length not in (4096, MINI_256K):
        raise ValueError("Expected a Mini DSpark sampler and supported context")
    long = length == MINI_256K
    if type(tp) is not int or tp not in mini_profiles.ALLOWED_TP:
        raise ValueError("Expected Mini DSpark TP1 or TP2")
    if tp > 1 and long:
        raise ValueError("Mini DSpark TP2 supports only the direct 4096-token profile, not 256K")
    if type(bundled) is not bool or (bundled and long):
        raise ValueError("Bundled Mini serving requires the 4096-token profile")
    trial = dict(
        runtime="plugin",
        mode="decode-graph",
        prefix_cache=long,
        tp=tp,
        chunk_budget=4096 if long else 512,
        max_seqs=4,
        api_validation=True,
    )
    spec = dict(
        method="dspark",
        model="/model" if bundled else "/mtp",
        num_speculative_tokens=7,
        draft_sample_method=sampler,
        rejection_sample_method="standard",
        use_local_argmax_reduction=False,
        kv_cache_dtype="bfloat16",
        attention_backend="TRITON_ATTN",
    )
    command = _serve_args(
        trial, spec, length, 16384 if long else 0, None, capture_requests=[width // 8 for width in WIDTHS]
    )
    return command + [
        "--block-size",
        "32",
        "--enable-chunked-prefill",
        "--enable-hybrid-kv-cache-manager",
        "--kv-cache-dtype",
        "bfloat16",
    ]


def _serve_args(trial, spec, max_model_len, retention, response_policy, *, capture_requests=None):
    chat = max_model_len == MINI_CHAT_LEN
    budget = trial.get("chunk_budget", 512)
    command = [
        "vllm",
        "serve",
        str(trial.get("checkpoint", "/model")),
        "--served-model-name",
        MODEL,
        "--host",
        "127.0.0.1",
        "--port",
        "18080",
        "--tokenizer-mode",
        "inkling",
        "--reasoning-parser",
        "inkling",
        "--tool-call-parser",
        "inkling",
        "--tensor-parallel-size",
        str(trial.get("tp", 1)),
        "--distributed-executor-backend",
        "mp",
        "--dtype",
        "bfloat16",
        "--enable-prefix-caching" if trial.get("prefix_cache") else "--no-enable-prefix-caching",
        "--max-model-len",
        str(max_model_len),
        "--max-num-batched-tokens",
        str(trial.get("chunk_budget", 512)),
        "--max-num-seqs",
        str(trial.get("max_seqs", 16)),
        "--disable-custom-all-reduce",
        "--disable-extensible-kv-cache",
        "--limit-mm-per-prompt",
        '{"image":0}',
    ]
    if trial.get("mode", "eager") == "eager":
        command.append("--enforce-eager")
    elif trial["mode"] == "decode-graph":
        if spec:
            # vLLM 0.35 limits draft graph shapes to the largest target graph.
            # Trimmed four needs 16 draft rows for two requests. Two target
            # requests give only 10 rows, so also capture four (20 rows).
            requests = [1, 2, 4] if trial.get("width_arm") == "trim4" else [1, 2]
            sizes = {
                "decode_cudagraph_capture_request_sizes": capture_requests or requests,
                "prefill_cudagraph_capture_token_sizes": [],
            }
        else:
            sizes = {"cudagraph_capture_sizes": [1, 2, *trial.get("concurrent_users", [])]}
        if (max_model_len != 4096 or trial.get("conv_tail_study")) and trial.get("max_seqs") == 1:
            sizes = {"cudagraph_capture_sizes": [1]}
        command.extend(
            [
                "--cudagraph-metrics",
                "--compilation-config",
                json.dumps(
                    {
                        "mode": 0,
                        "cudagraph_mode": "FULL_DECODE_ONLY",
                        **sizes,
                    }
                ),
            ]
        )
    else:
        command.extend(
            [
                "--cudagraph-metrics",
                "--compilation-config",
                json.dumps({"cudagraph_capture_sizes": CURVE_CONCURRENCY}),
            ]
        )
    if trial.get("api_validation"):
        command.extend(["--enable-auto-tool-choice", "--enable-prompt-tokens-details"])
    if trial["runtime"] == "plugin":
        command.extend(["--model-impl", "vllm"])
    if spec:
        command.extend(["--speculative-config", json.dumps(spec)])
    if trial.get("conv_tail_study"):
        if (
            trial["conv_tail_study"] not in ("control", "tail")
            or spec
            or trial["runtime"] != "plugin"
            or trial.get("tp") != 1
            or trial.get("max_seqs") != 1
            or trial.get("model", MINI) != MINI
            or max_model_len not in (4096, MINI_256K)
            or trial.get("prefix_cache") != (max_model_len != 4096)
        ):
            raise ValueError("Unexpected convolution study profile")
        command.extend(
            [
                "--block-size",
                "32",
                "--enable-chunked-prefill",
                "--enable-hybrid-kv-cache-manager",
                "--kv-cache-dtype",
                "bfloat16",
            ]
        )
    if chat:
        command.extend(
            [
                "--enable-chunked-prefill",
                "--enable-hybrid-kv-cache-manager",
                "--kv-cache-dtype",
                "bfloat16",
                "--default-chat-template-kwargs",
                json.dumps({"reasoning_effort": "high"}),
                "--override-generation-config",
                json.dumps({"max_new_tokens": MINI_CHAT_OUTPUT}),
            ]
        )
    if retention:
        command.extend(["--prefix-cache-retention-interval", str(retention)])
    if response_policy is not None:
        if (
            response_policy not in ("reserve64", "reserve64-zero")
            or max_model_len != 4096
            or budget != 512
            or trial.get("api_validation") is not True
            or trial.get("runtime") != "plugin"
            or trial.get("tp", 1) != 1
            or trial.get("model", MINI) != MINI
            or spec
        ):
            raise ValueError("Response policy requires ordinary Mini TP1 API validation at 4096/512")
        policy = "MiniZeroBudgetPolicy" if response_policy == "reserve64-zero" else "MiniResponsePolicy"
        command.extend(["--logits-processors", f"vllm_cdna2.models.inkling2_mini.response_policy:{policy}"])
    return command


def worker_evidence(trial, output, formats, version):
    tp = trial.get("tp")
    if type(tp) is not int or tp not in mini_profiles.ALLOWED_TP:
        raise ValueError("Expected Mini tensor-parallel size TP1 or TP2")
    output = Path(output)
    expected = [f"worker-{rank}.json" for rank in range(tp)]
    extra = (
        sorted(path.name for path in output.glob("worker-*.json") if path.name not in expected)
        if output.is_dir()
        else []
    )
    workers = []
    for rank in range(tp):
        record = read(output / f"worker-{rank}.json")
        if trial["tp"] == 2 and "nccl_p2p_disable" in trial:
            expected_flag = trial["nccl_p2p_disable"]
            if record.get("nccl_p2p_disable") != (str(expected_flag) if expected_flag is not None else None):
                raise ValueError("Wrong worker transport")
        if record.get("method", "none") != method(trial):
            raise ValueError("Unexpected speculative method on Mini worker")
        if (
            record["vllm"] != version
            or type(record.get("rank")) is not int
            or record["rank"] != rank
            or record["model"] != "vllm_cdna2.models.inkling2_mini.mini"
            or record["experts"] != "vllm_cdna2.models.inkling2.backend.moe"
            or record["loop_passes"] != trial["shape"]["loop_passes"]
            or tuple(record["formats"]) != formats
        ):
            raise ValueError(f"Unexpected Mini backend or precision on worker {rank}")
        if trial.get("runtime") == "plugin":
            cfg = models()[MINI]["config"]["text_config"]
            counts = [0] * cfg["num_hidden_layers"]
            for i, _ in visits(cfg):
                counts[i] += 1
            if (
                record.get("visits") != counts
                or record.get("kv") != "bfloat16"
                or record.get("activation") != "nvfp4/mxfp8"
            ):
                raise ValueError(f"Missing pass or dtype evidence on worker {rank}")
        workers.append(record)
    if extra:
        raise ValueError(f"Unexpected worker evidence file {extra[0]}")
    return workers


@contextmanager
def serving(trial, output, *, profile=False, engine=0, max_model_len=4096, retention=0):
    """Own one isolated loopback server and verify the worker backend before requests."""
    with socket.socket() as port_check:
        port_check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        port_check.bind(("127.0.0.1", 18080))
    (output / "logs").mkdir(parents=True, exist_ok=True)
    command = serve_command(
        trial,
        max_model_len=max_model_len,
        retention=retention,
        response_policy=os.environ.get("VLLM_CDNA2_MINI_RESPONSE_POLICY"),
    )
    env = dict(os.environ, VLLM_USE_RUST_FRONTEND="0", HF_HUB_OFFLINE="1", VLLM_NO_USAGE_STATS="1")
    if trial.get("target_profile") == "mini-image-4k":
        env["VLLM_MAX_IMAGE_PIXELS"] = "409600"
    elif trial.get("target_profile") == "mini-image-2048-4k":
        env["VLLM_MAX_IMAGE_PIXELS"] = "4194304"
    elif trial.get("target_profile") == "mini-image-4096-16k":
        env["VLLM_MAX_IMAGE_PIXELS"] = "16777216"
    env.pop("VLLM_CDNA2_DSPARK_VARIANT", None)
    env.pop("VLLM_CDNA2_MINI_WIDTH", None)
    env.pop("VLLM_CDNA2_CONV_TAIL", None)
    if trial.get("conv_tail_study") == "tail":
        env["VLLM_CDNA2_CONV_TAIL"] = "1"
    if "width_arm" in trial:
        env["VLLM_CDNA2_MINI_WIDTH"] = trial["width_arm"]
    if "dspark_variant" in trial:
        from vllm_cdna2.models.inkling2.dspark import VARIANTS

        if method(trial) != "dspark" or trial["dspark_variant"] not in VARIANTS:
            raise ValueError("Invalid DSpark checkpoint selection")
        env["VLLM_CDNA2_DSPARK_VARIANT"] = trial["dspark_variant"]
    for key in (
        "VLLM_CDNA2_TRAFFIC",
        "VLLM_CDNA2_SLOT_DIAGNOSTIC",
        "VLLM_CDNA2_CHUNK_DIAGNOSTIC",
        "VLLM_CDNA2_LAYER_DIAGNOSTIC",
        "VLLM_CDNA2_UNSPLIT_DIAGNOSTIC",
        "VLLM_CDNA2_TEACHER_TILE_DIAGNOSTIC",
    ):
        env.pop(key, None)
    if trial.get("api_validation"):
        env["VLLM_SERVER_DEV_MODE"] = "1"
    if trial["runtime"] == "plugin":
        env.update(
            VLLM_CDNA2_EVIDENCE_DIR=str(output.resolve()),
            VLLM_CDNA2_ENABLE="1",
            VLLM_PLUGINS="vllm_cdna2",
            VLLM_ROCM_USE_AITER="0",
        )
    if trial.get("slot_diagnostic"):
        env["VLLM_CDNA2_SLOT_DIAGNOSTIC"] = "1"
    if trial.get("traffic"):
        env["VLLM_CDNA2_TRAFFIC"] = "1"
    if trial.get("chunk_diagnostic"):
        env["VLLM_CDNA2_CHUNK_DIAGNOSTIC"] = "1"
        env.pop("VLLM_BATCH_INVARIANT", None)
        if trial["invariant"]:
            env["VLLM_BATCH_INVARIANT"] = trial["invariant"]
    if trial.get("teacher_tile"):
        if not (trial.get("layer_diagnostic") and trial.get("unsplit") and trial["mode"] == "eager"):
            raise ValueError("Teacher tile requires an eager unsplit layer diagnostic")
        env["VLLM_CDNA2_TEACHER_TILE_DIAGNOSTIC"] = "1"
    if trial.get("layer_diagnostic"):
        env["VLLM_CDNA2_LAYER_DIAGNOSTIC"] = "1"
        env["VLLM_CDNA2_UNSPLIT_DIAGNOSTIC"] = str(int(trial.get("unsplit", False)))
    if profile:
        command.extend(
            [
                "--profiler-config",
                json.dumps(
                    {
                        "profiler": "torch",
                        "torch_profiler_dir": str((output / "traces").resolve()),
                        "ignore_frontend": True,
                        "torch_profiler_with_stack": False,
                        "torch_profiler_dump_cuda_time_total": False,
                        "torch_profiler_use_gzip": False,
                    }
                ),
            ]
        )
    save(output / "server-command.json", command)
    with (output / "logs/server.log").open("w", encoding="utf-8") as logs:
        process = subprocess.Popen(
            command, env=env, stdout=logs, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            start = time.monotonic()
            while True:
                if process.poll() is not None:
                    raise RuntimeError("Mini exited during startup. See server.log")
                try:
                    call("/health", timeout=2)
                except (OSError, ValueError):
                    if time.monotonic() - start > 480:
                        raise TimeoutError("Mini startup deadline")
                    time.sleep(2)
                else:
                    break
            save(output / "startup.json", {"seconds": time.monotonic() - start})
            workers = []
            if trial["runtime"] == "plugin":
                from vllm_cdna2.runtime import check_version

                layers = models()[MINI]["config"]["text_config"]["num_hidden_layers"]
                formats = expert_formats(
                    read(Path(trial.get("checkpoint", "/model")) / "hf_quant_config.json"), layers
                )
                workers = worker_evidence(trial, output, formats, check_version())
            names = {r.get("device_name") for r in workers}
            if len(names) > 1:
                raise ValueError("Mixed device families")
            dispatch = {
                "device_name": next(iter(names), None),
                "mode_requested": trial.get("mode", "eager"),
                "workers": workers,
                "method": method(trial),
                "engine": engine,
                "prefix_cache": trial.get("prefix_cache", False),
                "server_pid": process.pid,
                "graph_replay_verified": False,
            }
            save(output / "dispatch.json", dispatch)
            yield dispatch
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()


def run_engine(trial, output, profile, engine, first_request=None):
    with serving(trial, output, profile=profile, engine=engine) as dispatch:
        if profile:
            from vllm_cdna2.profile import collect

            collect(
                output, trial.get("input_tokens", 512), trial.get("output_tokens", 32), trial.get("blocks", 3)
            )
            return {"verdict": "diagnostic", "trace": "torch ROCm worker kernels"}
        long = prompt_tokens(
            " Benchmark prompt using integers, names, and repeated words."
            if engine == 0
            else " Held-out measurements for a forest station on the hill."
        )
        alpha, beta = seeds(prompt_tokens)
        greedy_setup = None
        if trial["runtime"] == "plugin" and not trial.get("prefix_cache"):
            if engine and first_request is None:
                raise ValueError("Missing first-engine greedy reference")
            target, partner = inputs(alpha, beta, (65, 65))["AB"]
            greedy_setup = {"target": target, "partner": partner, "first_request": first_request}
            for row in greedy_checks(greedy_batch, **greedy_setup):
                append(output / "accuracy.jsonl", dict(row, engine=engine))
                if row["verdict"] == "failed":
                    save(
                        output / "first-failure.json",
                        {"schema_version": 2, "greedy_setup": greedy_setup, "failure": row},
                    )
                    return {
                        "verdict": "failed",
                        "isolation_failed": True,
                        "error": f"First divergence {row['case']} at generated token {row['position']}",
                    }
                if engine == 0 and row["case"] == "A-vs-AB":
                    first_request = row["expected"]
        geometries = [(65, 65)] if trial.get("screen") else GEOMETRIES
        for row in matrix(teacher, alpha, beta, output, geometries=geometries, greedy_setup=greedy_setup):
            append(output / "accuracy.jsonl", dict(row, engine=engine))
            if row["verdict"] != "pass":
                return {
                    "verdict": "failed",
                    "isolation_failed": row["stage"] == "isolation",
                    "error": f"First divergence {row['case']} at position {row['position']}",
                }
        if trial.get("slot_diagnostic"):
            if not all((output / f"rank-{r}/slots.jsonl").is_file() for r in range(trial["tp"])):
                raise ValueError("Missing per-rank diagnostic slot evidence")
            return {"verdict": "diagnostic", "coverage": "eager metadata and slots"}
        scores = Path("/oracle.json").is_file()
        if scores:
            for row in compare_oracle("/oracle.json", trial["revision"]):
                append(output / "accuracy.jsonl", dict(row, engine=engine))
                if row["verdict"] != "pass":
                    return {"verdict": "failed", "error": "Independent score regression"}
        for row in application("screening" if engine == 0 else "confirmation"):
            append(output / "accuracy.jsonl", dict(row, engine=engine))
            if row["verdict"] != "pass":
                return {"verdict": "failed", "error": "Application regression"}
        for length, size, label in [
            (128, 32, "smoke"),
            *((trial["input_tokens"], trial["output_tokens"], f"warmup-{i}") for i in range(3)),
        ]:
            row = stream_request((long * length)[:length], size, label)
            append(output / "warmups.jsonl", row)
            if row["status"] != "pass":
                return {"verdict": "failed", "error": f"Invalid {label}"}
        cells = [(trial["input_tokens"], trial["concurrency"], trial["blocks"])]
        if not trial.get("screen") and not trial.get("prefix_cache") and engine == 0:
            cells += [(1024, n, 3) for n in CURVE_CONCURRENCY if n > 1]
            cells += [(n, c, 3) for n in (128, 3840) for c in (1, 4)]
        logpath = output / "logs/server.log"
        for length, concurrency, repeats in cells:
            offset = logpath.stat().st_size
            for block in range(repeats):
                with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
                    batch = []
                    for slot in range(concurrency):
                        case = f"{length}-{block}-{slot}"
                        tokens = (long * length)[:length]
                        if concurrency > 1:
                            tokens[0] = 151 + slot
                        start = time.perf_counter()
                        batch.append(
                            (pool.submit(stream_request, tokens, trial["output_tokens"], case), case, start)
                        )
                    for job, case, start in batch:
                        try:
                            row = job.result()
                        except (OSError, ValueError, KeyError) as exc:
                            row = {
                                "status": "failed",
                                "error": str(exc),
                                "prompt_id": case,
                                "start": start,
                                "end": time.perf_counter(),
                                "input_tokens": length,
                                "output_tokens": None,
                                "ttft_s": None,
                                "tpot_s": None,
                            }
                        row.update(
                            block=block,
                            concurrency=concurrency,
                            engine=engine,
                            trial=trial["id"],
                            attempt=trial.get("attempt"),
                        )
                        append(output / "requests.jsonl", row)
            if trial.get("mode") == "graph":
                with logpath.open("rb") as handle:
                    handle.seek(offset)
                    counts = graph_counts(handle.read().decode(errors="replace"))
                dispatch.setdefault("graph_cells", []).append(
                    {
                        "length": length,
                        "concurrency": concurrency,
                        "full_graph_counts": counts,
                        "observed": counts.get(str(concurrency), 0) >= 2,
                    }
                )
        log = logpath.read_text(encoding="utf-8", errors="replace")
        dispatch["backend_log_lines"] = [
            line.strip()
            for line in log.splitlines()
            if any(k in line.lower() for k in ("backend", "graph", "aiter", "triton"))
        ][-60:]
        if trial.get("mode") == "graph":
            dispatch["graph_replay_verified"] = all(c["observed"] for c in dispatch["graph_cells"])
        save(output / "dispatch.json", dispatch)
        ok = all(
            r["status"] == "pass" and r["tpot_s"] and r["tpot_s"] > 0 for r in rows(output / "requests.jsonl")
        )
        return {
            "verdict": "provisional" if ok else "failed",
            "independent_reference": scores,
            "first_request": first_request,
        }


def mini(trial, output, profile=False):
    engines = []
    result = {}
    first_request = None
    for index in range(1 if profile else trial.get("starts", 2)):
        directory = output / f"engine-{index}"
        try:
            result = run_engine(trial, directory, profile, index, first_request)
            first_request = result.pop("first_request", None)
        finally:
            for filename in ("accuracy.jsonl", "requests.jsonl"):
                items = rows(directory / filename)
                if items:
                    save_rows(output / filename, rows(output / filename) + items)
            if (directory / "dispatch.json").exists():
                engines.append(read(directory / "dispatch.json"))
            save(
                output / "dispatch.json",
                {
                    "engines": engines,
                    "graph_replay_verified": bool(engines)
                    and all(e["graph_replay_verified"] for e in engines),
                },
            )
        if profile and result.get("verdict") == "diagnostic":
            save(output / "trace-summary.json", read(directory / "profile.json"))
        if result["verdict"] != "provisional":
            break
    if profile or trial.get("slot_diagnostic"):
        return result
    result.update(
        fresh_starts=len(engines),
        coverage="Mini HTTP regression and supplied scores"
        if result.get("independent_reference")
        else "Mini HTTP regression only",
    )
    return result
