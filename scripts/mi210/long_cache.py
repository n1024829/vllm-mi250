"""Isolated BF16 capacity and retrieval check, separate from the 4K Mini gates."""
import argparse
import math
from pathlib import Path
import re
import time

from cdna2 import serve
from cdna2.io import digest, save
from cdna2.mini_frames import END, EOS, MODEL, TEXT, summary
from cdna2.models import MINI, model_shape, models

CONTEXT = serve.MINI_256K
MAXIMUM = serve.MINI_1M
NEEDLES = {"amber": "Q7X9", "cobalt": "R3N8", "jade": "M2K5"}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def command(trial, length, retention=0):
    if length not in (CONTEXT, MAXIMUM):
        raise ValueError("Expected a long-context diagnostic")
    return serve.serve_command(trial, max_model_len=length, retention=retention)


def failure(log, length):
    """Recognise only the explicit planner refusal. Do not infer a VRAM skip from a crash."""
    pattern = (r"To serve at least one request with the model's max seq len "
               r"\((\d+)\), \(([0-9.]+) GiB KV cache is needed, which is larger than the available "
               r"KV cache memory \(([0-9.]+) GiB\)\.(?: Based on the available memory, "
               r"the estimated maximum model length is (\d+)\.)?")
    entries = set(re.findall(pattern, log))
    if len(entries) != 1:
        return None
    size, needed, available, estimate = entries.pop()
    if int(size) != length or not float(needed) > float(available) > 0:
        return None
    return dict(admitted=False, required_gib=float(needed), available_gib=float(available),
                estimated_limit=int(estimate) if estimate else None)


def build(tokenizer, length):
    """Compose the exact native low-effort user frame at the token boundary."""
    from vllm.renderers.inkling import _HfBackedTmlTokenizer
    from vllm.renderers.inkling_encoding import render_inkling2_messages

    enc = _HfBackedTmlTokenizer(tokenizer, split_special_tokens=True)
    return build_encoded(enc, render_inkling2_messages, length)


def build_encoded(enc, render_inkling2_messages, length):
    """Allow the pinned desktop renderer to prepare identical private token IDs."""

    def render(text):
        return render_inkling2_messages([dict(role="user", content=text)], enc, reasoning_effort=.2)

    start = "Remember the following three labels and their codes. Ignore the intervening notes.\n"
    prefix = render(start)
    require(prefix[-1] == END and prefix[-len(enc.encode_text(start))-1:-1] == enc.encode_text(start),
            "native framing")
    history = prefix[:-1]
    total = length - 768
    pad = enc.encode_text(" blue pebble")
    require(pad and all(0 <= i < 199998 for i in pad), "unsafe padding")

    def filler(n):
        require(n >= 0, "length")
        return (pad * math.ceil(n / len(pad)))[:n]

    positions = (128, total // 2, total - 128)
    for (label, symbol), index in zip(NEEDLES.items(), positions, strict=True):
        history.extend(filler(index - len(history)))
        history.extend(enc.encode_text(f"\nThe {label} code is {symbol}.\n"))
    history.extend(filler(total - len(history)))
    suffixes = {}
    for label in NEEDLES:
        first = enc.encode_text(label.title() + " lookup. ")
        last = enc.encode_text(f"\nWhat was the {label} code? Reply with only that code.") + [END]
        suffixes[label] = first + filler(512 - len(first) - len(last)) + last
    require(len(history) == total and all(len(v) == 512 for v in suffixes.values())
            and len({v[0] for v in suffixes.values()}) == 3, "branch boundaries")
    return history, suffixes


def answer(tokenizer, choice):
    ids = choice["token_ids"]
    finished = choice["finish_reason"] == "stop" and ids[-2:] == [END, EOS]
    frame = summary(dict(choices=[dict(choice, message={})]))
    visible = ""
    if finished and frame["state"] == "ended" and not frame["malformed"] and not frame["raw_calls"]:
        # Decode visible text only, never a reasoning span.
        for i, token in enumerate(ids):
            if token == TEXT and i and ids[i-1] == MODEL:
                visible += tokenizer.decode(ids[i+1:ids.index(END, i+1)])
    return visible.strip(), frame


def query(tokenizer, prompt, label, expected_hits):
    body = dict(model=serve.MODEL, prompt=prompt, add_special_tokens=False,
                return_token_ids=True, skip_special_tokens=False, temperature=0,
                seed=7, max_tokens=256, logprobs=1)
    start = time.monotonic()
    raw = serve.call("/v1/completions", body, timeout=6600 if len(prompt) > CONTEXT else 3900)
    elapsed = time.monotonic() - start
    choice, = raw["choices"]
    ids, usage = choice["token_ids"], raw["usage"]
    require(choice["prompt_token_ids"] == prompt and len(prompt) == usage["prompt_tokens"]
            and 0 < len(ids) == usage["completion_tokens"] <= 256, "silent truncation or accounting error")
    hits = usage["prompt_tokens_details"]["cached_tokens"]
    visible, frame = answer(tokenizer, choice)
    scores = choice["logprobs"]["token_logprobs"]
    require(len(scores) == len(ids) and all(math.isfinite(t) for t in scores), "scores")
    return dict(case=label, prompt_tokens=len(prompt), prompt_sha256=digest(prompt),
                generated=len(ids), generated_sha256=digest(ids), raw_finish=frame["raw_finish"],
                eos=frame["eos"], malformed=frame["malformed"], reasoning_count=frame["reasoning_count"],
                passed=visible == NEEDLES[label], cached_tokens=hits, expected_hits=expected_hits,
                elapsed=elapsed), scores


def timed_inputs(tokenizer, branches):
    """Fourteen distinct first tokens prevent accidental hits inside a turn."""
    from vllm.renderers.inkling import _HfBackedTmlTokenizer

    enc = _HfBackedTmlTokenizer(tokenizer, split_special_tokens=True)
    used = {suffix[0] for suffix in branches.values()}
    for index, initial in enumerate("BDEFGHIKLMNOPQ"):
        prefix = enc.encode_text(initial + ". ")
        require(prefix and prefix[0] not in used and all(0 <= t < 199998 for t in prefix),
                "overlapping timing prefixes")
        used.add(prefix[0])
        # Preserve the final question and native frame boundary.
        suffix = list(branches.values())[index % len(branches)]
        yield prefix + suffix[len(prefix):]


def stream(prompt, expected, index):
    """Time a fixed-length turn, including the cost of sending the full prompt."""
    data = serve.stream_request(prompt, 256, index, timeout=6600 if not expected else 300, report_cache=True)
    require(data["status"] == "pass" and data["first_event_tokens"] == 1
            and data["token_events"] > 1, "incomplete timing stream")
    hits = data["cached_tokens"]
    phase = "startup" if not index else "warmup" if index < 4 else "measured"
    return dict(phase=phase, repetition=index, prompt_tokens=len(prompt), prompt_sha256=digest(prompt),
                generated=data["output_tokens"], generated_sha256=digest(data["output_token_ids"]),
                cached_tokens=hits, expected_hits=expected, passed=hits == expected,
                token_events=data["token_events"], ttft_s=data["ttft_s"], tpot_s=data["tpot_s"],
                elapsed=data["end"] - data["start"])


def branch_points(history, branches, retention):
    """Simulate edits between periodic checkpoints in descending prefix order."""
    require(len(history) == 262144 and retention in (4096, 16384), "wrong boundary profile")
    for i, missing in enumerate((1, 64, 4096, 8193, 16383)):
        end = len(history) - missing
        # The final code can be absent. Ask only about earlier labels.
        label = ("amber", "cobalt")[i % 2]
        suffix = branches[label]
        require(len(suffix) == 512 and suffix[0] != history[end], "ambiguous prefix")
        yield end, label, history[:end] + suffix, end // retention * retention


def run(out, length, retention=0, parity=False, timing=False, boundaries=False, *, budget=None,
        conv_tail_study=None):
    from cdna2.bench import build_identity
    from cdna2_inkling.ops import attention
    from inkling_helpers.inkling_api_preflight import _tokenizer
    require(getattr(attention, "MINI_PARITY", False) is parity, "wrong attention site")
    if parity:
        require(length == CONTEXT and hasattr(attention, "_bounded_prefill"), "need bounded parity prefill")
    if timing:
        require(retention > 0, "select a periodic checkpoint for timed branches")
    if boundaries:
        require(length == CONTEXT and retention in (4096, 16384) and not timing,
                "boundary checks use 256K natural-stop requests")
    trial = dict(runtime="plugin", checkpoint="/model", shape=model_shape(models()[MINI]),
                 tp=1, prefix_cache=True, api_validation=True, mode="decode-graph")
    if budget is not None:
        trial.update(chunk_budget=budget, max_seqs=1)
    if conv_tail_study:
        trial.update(conv_tail_study=conv_tail_study)
    command(trial, length, retention)  # Validate the profile before creating any output.
    out.mkdir()
    report = dict(diagnostic=True, length=length, retention=retention, parity=parity,
                  chunk_budget=trial.get("chunk_budget", 512),
                  checks=[], **build_identity())
    path = out / "receipt.json"
    try:
        with serve.serving(trial, out, max_model_len=length, retention=retention) as dispatch:
            config = serve.call("/server_info?config_format=json")["vllm_config"]
            cache = config["cache_config"]
            require(dispatch["method"] == "none" and len(dispatch["workers"]) == 1
                    and dispatch["workers"][0]["kv"] == "bfloat16"
                    and config["model_config"]["max_model_len"] == length
                    and config["scheduler_config"]["max_num_batched_tokens"] == report["chunk_budget"]
                    and config["scheduler_config"]["max_num_seqs"] == trial.get("max_seqs", 16)
                    and config["parallel_config"]["world_size"] == 1
                    and cache["prefix_cache_retention_interval"] == retention
                    and cache["enable_prefix_caching"] is True and cache["kv_cache_size_tokens"] >= length,
                    "wrong deployment")
            align = serve.mini_cache_alignment(cache)
            report.update(admitted=True, alignment=align, capacity=cache["kv_cache_size_tokens"],
                          concurrency=cache["kv_cache_max_concurrency"])
            save(path, report)
            if length == MAXIMUM and not timing:
                # This is solely a capacity check, never a successful million-token generation.
                return
            tokenizer = _tokenizer("/model")
            history, branches = build(tokenizer, length)
            require(len(history) % align == 0 and serve.call("/reset_prefix_cache", {})["success"],
                    "cache reset or history alignment")
            log = out / "logs/server.log"
            offset = log.stat().st_size
            if timing:
                report["timings"] = []
                for i, suffix in enumerate(timed_inputs(tokenizer, branches)):
                    row = stream(history + suffix, len(history) if i else 0, i)
                    report["timings"].append(row)
                    save(path, report)
                    require(row["passed"], "unexpected recomputation in timed turn")
            first = None
            for i, label in enumerate(("amber", "cobalt", "jade", "amber")):
                expected = 0 if not timing and i == 0 else len(history)
                if i == 3:
                    expected += (511 // align) * align
                row, scores = query(tokenizer, history + branches[label], label, expected)
                if i == 0:
                    first = scores
                if i == 3:
                    row["token_match"] = row["generated_sha256"] == report["checks"][0]["generated_sha256"]
                    if row["token_match"]:
                        row["max_difference"] = max(abs(a-b) for a,b in zip(first, scores, strict=True))
                report["checks"].append(row)
                save(path, report)
                print(label, row["generated"], row["cached_tokens"], row["passed"], flush=True)
                require(row["cached_tokens"] == expected, "unexpected history reuse")
            if boundaries:
                report["branches"] = []
                for end, label, prompt, expected in branch_points(history, branches, retention):
                    row, _ = query(tokenizer, prompt, label, expected)
                    report["branches"].append(dict(row, history=end))
                    save(path, report)
                    require(row["cached_tokens"] == expected, "unexpected partial reuse")
            counts = serve.graph_counts(log.read_bytes()[offset:].decode(errors="replace"))
            report.update(graph_replay_verified=counts.get("1", 0) >= 2, full_graph_counts=counts)
            save(path, report)
            require(report["graph_replay_verified"], "missing full decode replay")
    except RuntimeError:
        if "admitted" in report:
            raise
        record = failure((out / "logs/server.log").read_text(errors="replace"), length)
        if not record:
            raise
        report.update(record)
        save(path, report)
        print(record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("length", type=int, choices=[CONTEXT, MAXIMUM])
    parser.add_argument("output", type=Path)
    parser.add_argument("--max-num-batched-tokens", type=int, choices=serve.MINI_SCAN_BUDGETS[1:],
                        help="Use the selected larger prefill budget, required for 256K")
    parser.add_argument("--retention", type=int, default=0,
                        help="Save periodic sliding-window checkpoints for branching conversations")
    parser.add_argument("--parity", action="store_true", help="Require the bounded Mini parity build")
    parser.add_argument("--timing", action="store_true",
                        help="Time cold and cached 256-token streams before natural-stop retrieval")
    parser.add_argument("--boundaries", action="store_true",
                        help="Probe five edits at and between periodic checkpoints")
    args = parser.parse_args()
    if args.length == CONTEXT and args.max_num_batched_tokens is None:
        parser.error("256K requires --max-num-batched-tokens above 512 after the short scan")
    run(args.output, args.length, args.retention, args.parity, args.timing, args.boundaries,
        budget=args.max_num_batched_tokens)
