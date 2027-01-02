"""Mini 1M request protocol for a separately managed local server.

Only the request contract is evaluated here. The Phase 1 worker evidence,
placement, cache binding and device qualification are separate gates.
"""

import argparse
import json
import math
import time
import urllib.error
import urllib.request
from functools import lru_cache
from pathlib import Path

from vllm_cdna2.io import append, canonical, save, sha
from vllm_cdna2.models.inkling2_mini import mini_long

PROFILE = mini_long.ONE_M
CAP = 32
SEED = 7
PRODUCER_SEED = 20261226
LIMIT_S = 720
LIMIT_ERROR = "context-length-exceeded"
FILES = ("plan.json", "requests.jsonl", "summary.json")


def plan_entries(tp, *, full_reply=False):
    if type(full_reply) is not bool:
        raise ValueError("Expected a boolean full-reply flag")
    cap = PROFILE.reply_tokens if full_reply else CAP
    capacity = mini_long.kv_capacity(PROFILE, tp)
    alignment = math.lcm(mini_long.BLOCK_SIZE, capacity["layout"]["full"]["block_tokens"])
    prefix = PROFILE.input_tokens
    cases = (
        (
            "cold-producer",
            "producer",
            mini_long.PromptRecipe(PRODUCER_SEED, prefix + PROFILE.suffix_tokens),
            0,
        ),
        (
            "warm-reader",
            "reader",
            mini_long.PromptRecipe(
                PRODUCER_SEED, prefix + mini_long.READER_SUFFIX_TOKENS, markers=((prefix, 0),)
            ),
            prefix // alignment * alignment,
        ),
        (
            "over-limit-negative",
            "negative",
            mini_long.PromptRecipe(PRODUCER_SEED + 1, PROFILE.position_limit),
            None,
        ),
    )
    if full_reply:
        # Keep the original three cases intact. Change the first suffix token
        # again so a warm retry cannot simply replay the previous reader.
        cases += (
            (
                "post-rejection-branch",
                "reader",
                mini_long.PromptRecipe(
                    PRODUCER_SEED, prefix + mini_long.READER_SUFFIX_TOKENS, markers=((prefix, 1),)
                ),
                prefix // alignment * alignment,
            ),
        )
    entries = []
    for index, (case, role, recipe, cached) in enumerate(cases):
        negative = role == "negative"
        if not negative:
            mini_long.validate_request_geometry(
                PROFILE, prompt_tokens=recipe.length, reply_tokens=cap, role=role
            )
        entries.append(
            dict(
                case=case,
                role=role,
                phase=f"measured-{index}",
                recipe=recipe,
                cap=1 if negative else cap,
                expected_cached_tokens=cached,
                draft_replay_boundary=prefix if role == "reader" else None,
            )
        )
    return entries


@lru_cache(maxsize=4)
def _recipe(recipe):
    return canonical(mini_long.recipe_summary(recipe))


def plan(tp, sampler, port, *, full_reply=False):
    server = mini_long.serve_contract(PROFILE, tp, sampler, port, evidence_dir="evidence")
    config = mini_long.validate_serve_contract(
        **server, profile_name=PROFILE.name, tp=tp, sampler=sampler, port=port, evidence_dir="evidence"
    )
    return dict(
        schema_version=1,
        scope="full-reply-requests-only" if full_reply else "requests-only",
        server=server,
        config=config,
        capacity=mini_long.kv_capacity(PROFILE, tp),
        caveat=PROFILE.caveat,
        cold_limit_s=LIMIT_S,
        requests=[
            dict(entry, recipe=json.loads(_recipe(entry["recipe"])))
            for entry in plan_entries(tp, full_reply=full_reply)
        ],
    )


def length_rejection(exc):
    # Never retain server text. A transport, auth or unrelated validation failure
    # cannot prove that the position limit was enforced.
    if exc.code != 400:
        return False
    try:
        doc = json.loads(exc.read(65536))
        error = doc.get("error", doc)
        message = error.get("message", "").lower()
    except (ValueError, AttributeError, OSError):
        return False
    return error.get("code") == "context_length_exceeded" or any(
        phrase in message for phrase in ("maximum context length", "maximum model length", "input too long")
    )


def extract_cached_tokens(usage):
    if not isinstance(usage, dict):
        return None
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict):
        value = details.get("cached_tokens")
        if type(value) is int and value >= 0:
            return value
    value = usage.get("cached_tokens")
    if type(value) is int and value >= 0:
        return value
    return None


def _long_completion_request(
    base,
    recipe,
    cap,
    *,
    timeout,
    sampler,
    case,
    role,
    phase,
    expected_cached_tokens,
    draft_replay_boundary,
    expect_rejection=False,
):
    prompt = mini_long.recipe_tokens(recipe)
    temperature = 0 if sampler == "greedy" else 1.0
    body = {
        "model": mini_long.MODEL_NAME,
        "prompt": prompt,
        "max_tokens": cap,
        "seed": SEED,
        "ignore_eos": True,
        "stream": True,
        "add_special_tokens": False,
        "skip_special_tokens": False,
        "return_token_ids": True,
        "stream_options": {"include_usage": True},
    }
    if sampler == "greedy":
        body["temperature"] = 0
    else:
        body["temperature"] = 1.0
        body["top_p"] = 1.0
        body["top_k"] = -1
    start = time.perf_counter()
    first = last = None
    token_count = 0
    token_events = 0
    finish = None
    usage = None
    done = False
    error = None
    http_status = None
    prompt_matches = False

    def finish_row(status, output_tokens):
        end = time.perf_counter()
        first_time = first if first is not None else start
        last_time = last if last is not None else first_time
        row = mini_long.request_summary(
            recipe,
            cap=cap,
            start=start,
            first=first_time,
            last=last_time,
            end=end,
            output_tokens=output_tokens,
            finish_reason=finish,
            status=status,
        )
        row.update(
            case=case,
            role=role,
            phase=phase,
            cached_tokens=extract_cached_tokens(usage),
            expected_cached_tokens=expected_cached_tokens,
            draft_replay_boundary=draft_replay_boundary,
            error=error,
            http_status=http_status,
            temperature=temperature,
            seed=SEED,
            ignore_eos=True,
            stream=True,
        )
        return row

    try:
        request = urllib.request.Request(
            base + "/v1/completions",
            json.dumps(body).encode("utf-8"),
            {"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            http_status = getattr(response, "status", 200)
            if expect_rejection:
                error = f"Over-limit request was accepted (HTTP {http_status})"
                return finish_row("failed", 0)
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    done = True
                    break
                chunk = json.loads(payload)
                if chunk.get("error"):
                    raise ValueError("Completion error")
                for choice in chunk.get("choices", []):
                    if (
                        type(choice.get("index")) is not int
                        or choice["index"] != 0
                        or finish is not None
                        or usage is not None
                    ):
                        raise ValueError("Unexpected completion stream choice")
                    echo = choice.get("prompt_token_ids")
                    if echo is not None:
                        if echo != prompt or not all(type(token) is int for token in echo):
                            raise ValueError("Completion prompt token sequence changed")
                        prompt_matches = True
                    part = choice.get("token_ids") or []
                    if part:
                        now = time.perf_counter()
                        if any(
                            type(token) is not int or not 0 <= token < mini_long.VOCAB_SIZE for token in part
                        ):
                            raise ValueError("Invalid completion token ID")
                        token_events += 1
                        if first is None:
                            first = now
                        last = now
                        token_count += len(part)
                    if choice.get("finish_reason"):
                        if choice["finish_reason"] != "length":
                            raise ValueError("Unexpected stop")
                        finish = "length"
                if chunk.get("usage"):
                    if not finish or usage is not None:
                        raise ValueError("Premature or repeated completion usage")
                    usage = chunk["usage"]
        if not done:
            raise ValueError("Missing completion stream terminator")
    except urllib.error.HTTPError as exc:
        http_status = exc.code
        detail = f"HTTP {exc.code}"
        if expect_rejection and length_rejection(exc):
            error = LIMIT_ERROR
            return finish_row("rejected", 0)
        error = detail
        return finish_row("failed", min(token_count, cap))
    except Exception as exc:
        error = type(exc).__name__
        if token_count > cap:
            error = f"{error}; completion exceeded fixed cap"
        return finish_row("failed", min(token_count, cap))

    if token_count > cap:
        error = f"Completion exceeded fixed cap ({token_count} > {cap})"
    complete = (
        http_status == 200
        and error is None
        and done
        and prompt_matches
        and finish == "length"
        and token_count == cap
        and isinstance(usage, dict)
        and type(usage.get("prompt_tokens")) is int
        and type(usage.get("completion_tokens")) is int
        and usage.get("prompt_tokens") == recipe.length
        and usage.get("completion_tokens") == token_count
        and token_events > 0
    )
    if not complete and error is None:
        error = "Incomplete fixed-cap completion response"
    return finish_row("complete" if complete else "failed", min(token_count, cap))


def completion_summary(records, tp, sampler, *, full_reply=False):
    """Rebuild every accepted field. Unknown fields and token arrays cannot pass."""
    if sampler not in mini_long.SAMPLERS:
        raise ValueError("Unknown sampler")
    previous = 0
    for entry, row in zip(plan_entries(tp, full_reply=full_reply), records, strict=True):
        negative = entry["role"] == "negative"
        times = row["timings"]
        if times["start"] < previous:
            raise ValueError("Overlapping requests")
        previous = times["end"]
        if negative and not times["start"] == times["first"] == times["last"]:
            raise ValueError("Over-limit response reported tokens")
        expected = mini_long.request_summary(
            entry["recipe"],
            cap=entry["cap"],
            start=times["start"],
            first=times["first"],
            last=times["last"],
            end=times["end"],
            output_tokens=0 if negative else entry["cap"],
            finish_reason=None if negative else "length",
            status="rejected" if negative else "complete",
        )
        expected.update({k: v for k, v in entry.items() if k != "recipe"})
        expected.update(
            cached_tokens=entry["expected_cached_tokens"],
            error=LIMIT_ERROR if negative else None,
            http_status=400 if negative else 200,
            temperature=0 if sampler == "greedy" else 1.0,
            seed=SEED,
            ignore_eos=True,
            stream=True,
        )
        if canonical(row) != canonical(expected):
            raise ValueError(f"Invalid {entry['case']} evidence")
    ttft = records[0]["timings"]["ttft_s"]
    if ttft > LIMIT_S:
        raise ValueError("Cold prefill exceeded 720 seconds")
    return dict(
        scope="full-reply-requests-only" if full_reply else "requests-only",
        device_claim=False,
        tp=tp,
        sampler=sampler,
        cold_ttft_s=ttft,
        cached_tokens=records[1]["cached_tokens"],
        over_limit_rejected=True,
    )


def manifest(root):
    return dict(schema_version=1, files={name: sha(root / name) for name in FILES})


def review(root, tp, sampler, port, *, full_reply=False):
    if root.is_symlink() or {p.name for p in root.iterdir()} != {*FILES, "manifest.json"}:
        raise ValueError("Unexpected or incomplete evidence directory")
    for path in root.iterdir():
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 65536:
            raise ValueError("Invalid evidence file")

    def unique(pairs):
        if len(pairs) != len(dict(pairs)):
            raise ValueError("Duplicate evidence key")
        return dict(pairs)

    def verify(name, expected):
        saved = json.loads((root / name).read_text(), object_pairs_hook=unique)
        if canonical(saved) != canonical(expected):
            raise ValueError(f"Invalid {name}")

    verify("manifest.json", manifest(root))
    verify("plan.json", plan(tp, sampler, port, full_reply=full_reply))
    records = [
        json.loads(line, object_pairs_hook=unique)
        for line in (root / "requests.jsonl").read_text().splitlines()
    ]
    result = completion_summary(records, tp, sampler, full_reply=full_reply)
    verify("summary.json", result)
    return result


def run(root, tp, sampler, port, *, full_reply=False):
    protocol = plan(tp, sampler, port, full_reply=full_reply)
    root.mkdir(mode=0o700)
    save(root / "plan.json", protocol)
    records = []
    for entry in plan_entries(tp, full_reply=full_reply):
        negative = entry["role"] == "negative"
        row = _long_completion_request(
            f"http://{mini_long.HOST}:{port}",
            **entry,
            sampler=sampler,
            timeout=1800,
            expect_rejection=negative,
        )
        append(root / "requests.jsonl", row)
        records.append(row)
        if (
            row["status"] != ("rejected" if negative else "complete")
            or row["cached_tokens"] != entry["expected_cached_tokens"]
            or (entry["role"] == "producer" and row["timings"]["ttft_s"] > LIMIT_S)
        ):
            raise ValueError(f"Failed {entry['case']}")
    save(root / "summary.json", completion_summary(records, tp, sampler, full_reply=full_reply))
    save(root / "manifest.json", manifest(root))
    return review(root, tp, sampler, port, full_reply=full_reply)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "run", "review"))
    parser.add_argument("--tp", type=int, choices=PROFILE.allowed_tp, required=True)
    parser.add_argument("--sampler", choices=mini_long.SAMPLERS, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--attempt", type=Path)
    parser.add_argument(
        "--full-reply", action="store_true", help="Force 256 tokens and check a new branch after rejection"
    )
    args = parser.parse_args()
    if (args.action == "plan") != (args.attempt is None):
        parser.error("--attempt is required only for run and review")
    if args.action == "plan":
        result = plan(args.tp, args.sampler, args.port, full_reply=args.full_reply)
    else:
        action = run if args.action == "run" else review
        result = action(args.attempt, args.tp, args.sampler, args.port, full_reply=args.full_reply)
    print(canonical(result))


if __name__ == "__main__":
    main()
