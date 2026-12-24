"""Additional offline checks for private Mini study outputs. Never grants qualification."""

import argparse
import json
import math
import re
from pathlib import Path
from statistics import median

from vllm_cdna2 import catalog
from vllm_cdna2.io import digest, read, rows, sha

BASE = 262144
CODES = ("745193", "382657", "916284")


class Invalid(ValueError):
    """Only constant, non-sensitive messages may be reported."""


def check(ok, message):
    if not ok:
        raise Invalid(message)


def positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def memory(directory, bus):
    # sysfs may report every card on the host. Never infer the allocation
    # from the highest memory use or the first device in a sample.
    used, times = [], []
    capacity = None
    for sample in rows(directory / "hbm.jsonl"):
        records = [d for d in sample["hbm_devices"] if d["bus"] == bus]
        check(len(records) == 1, "Missing or ambiguous allocated device")
        device = records[0]
        now, size, total = sample["time"], device["used_bytes"], device["total_bytes"]
        check(positive(now) and (not times or now > times[-1]), "Invalid sample time")
        check(
            type(size) is type(total) is int and 0 < size <= total and capacity in (None, total),
            "Invalid HBM sample",
        )
        capacity = total
        times.append(now)
        used.append(size)
    check(len(used) >= 2, "Insufficient HBM samples")
    return dict(
        samples=len(used),
        peak_bytes=max(used),
        free_at_peak_bytes=capacity - max(used),
        last_minus_first_bytes=used[-1] - used[0],
        duration_s=times[-1] - times[0],
        largest_gap_s=max(b - a for a, b in zip(times, times[1:])),
    )


def proof(directory, phase, seed, clients):
    data = read(directory / f"{phase}.json")
    requests = data["requests"]
    check(
        data["phase"] == phase
        and type(data["seed"]) is type(data["clients"]) is int
        and data["seed"] == seed
        and data["clients"] == len(requests) == clients
        and positive(data["aggregate_tps"])
        and len({r["prompt"] for r in requests}) == clients,
        "Invalid cohort identity or count",
    )
    for row in requests:
        check(
            all(re.fullmatch("[0-9a-f]{64}", row[k]) for k in ("prompt", "output"))
            and row["finish"] in ("stop", "length")
            and type(row["tokens"]) is int
            and row["tokens"] > 1
            and all(positive(row[k]) for k in ("elapsed", "ttft", "decode_tps"))
            and row["elapsed"] > row["ttft"],
            "Invalid request evidence",
        )
    return data


def paired(a, b, *, fusion):
    for group in (a, b):
        history = group["history"]
        check(
            set(history) == {r["prompt"] for r in group["requests"]}
            and all(
                type(path) is list and path and all(type(k) is int and 0 <= k <= 7 for k in path)
                for path in history.values()
            ),
            "Invalid verifier history",
        )
    for left, right in zip(a["requests"], b["requests"], strict=True):
        check(left["prompt"] == right["prompt"], "Changed paired prompt")
        check(left["finish"] != "stop" or right["finish"] == "stop", "Lost a natural completion")
        if fusion:
            check(all(left[k] == right[k] for k in ("output", "finish", "tokens")), "Fusion output drift")
    matched = a["history"] == b["history"]
    check(matched or not fusion, "Fusion verifier work differs")
    return matched


def distribution(values):
    x = sorted(values)
    return dict(
        count=len(x), median=median(x), minimum=x[0], maximum=x[-1], p95=x[math.ceil(0.95 * len(x)) - 1]
    )


def stats(groups):
    return dict(
        ttft_s=distribution(r["ttft"] for g in groups for r in g["requests"]),
        elapsed_s=distribution(r["elapsed"] for g in groups for r in g["requests"]),
        decode_tps=distribution(r["decode_tps"] for g in groups for r in g["requests"]),
        aggregate_tps=distribution(g["aggregate_tps"] for g in groups),
    )


def verified(directory, phase, seed, clients):
    data = proof(directory, phase, seed, clients)
    check_streams(directory, data)
    return data


def short(root, bus, *, fusion):
    arms = ["control", "A"] if fusion else ["greedy", "probabilistic"]
    reports = []
    reference = None
    for index in (0, 1):
        order = read(root / f"order-{index}.json")
        check(order["order"] == (arms[::-1] if index else arms), "Wrong launch order")
        check(order["assessment"]["blocking"] == [], "Upstream study reported a blocking regression")
        directories = [root / f"{index}-{arm}" for arm in arms]
        seed = 7 if fusion else 181211 + index
        if not fusion:
            check(order["seed"] == seed, "Wrong sampler seed")
            for directory in directories:
                for i in range(4):
                    before, after = [
                        verified(directory, f"{tag}-{i}", seed, 1)["requests"][0]
                        for tag in ("before", "after")
                    ]
                    check(
                        before["prompt"] == digest([151 + i] * 128)
                        and all(before[k] == after[k] for k in ("prompt", "output", "finish", "tokens"))
                        and before["tokens"] == 64
                        and before["finish"] == "length",
                        "Frozen replay drift",
                    )
        metrics = {}
        for kind in ("app",) if fusion else ("fixed", "natural"):
            for n in (1, 2, 4) if fusion else (1, 4):
                pairs = []
                matched = 0
                for repeat in range(2 if fusion else 1):
                    seen = []
                    for i in range((12 if fusion else 8) // n):
                        phase = f"app-{n}-{repeat}-{i}" if fusion else f"{kind}-{n}-{i}"
                        pair = [verified(d, phase, seed, n) for d in directories]
                        matched += paired(*pair, fusion=fusion)
                        if kind == "fixed":
                            check(
                                all(
                                    r["finish"] == "length" and r["tokens"] == 32
                                    for g in pair
                                    for r in g["requests"]
                                ),
                                "Fixed workload changed",
                            )
                        seen.extend(r["prompt"] for r in pair[0]["requests"])
                        pairs.append(pair)
                    check(len(set(seen)) == (12 if fusion else 8), "Repeated application in one pass")
                    if reference is None:
                        reference = seen
                    check(seen == (reference[::-1] if index else reference), "Application order drift")
                metrics[f"{kind}-{n}"] = dict(
                    matched_histories=matched,
                    groups=len(pairs),
                    **{arm: stats([pair[j] for pair in pairs]) for j, arm in enumerate(arms)},
                )
        reports.append(
            dict(
                order=arms[::-1] if index else arms,
                metrics=metrics,
                memory={arm: memory(d, bus) for arm, d in zip(arms, directories, strict=True)},
            )
        )
    return reports


def decoded(tokenizer):
    from tokenizers import Tokenizer

    (entry,) = [f for f in catalog.models()[catalog.MINI]["files"] if f["name"] == "tokenizer.json"]
    check(tokenizer and sha(tokenizer) == entry["sha256"], "Wrong Mini tokenizer")
    return Tokenizer.from_file(str(tokenizer)).decode


def private(directory, phase, seed, n, cap):
    return check_streams(directory, proof(directory, phase, seed, n), cap)


def check_streams(directory, data, cap=None):
    raw = read(directory / f"{data['phase']}-private.json")
    for row, receipt in zip(raw, data["requests"], strict=True):
        prompt, answer = row["prompt_token_ids"], row["output_token_ids"]
        hits = row.get("cached_tokens")
        check(
            prompt
            and digest(prompt) == receipt["prompt"]
            and digest(answer) == receipt["output"]
            and len(answer) == receipt["tokens"] == row["completion_tokens"]
            and row["finish"] == receipt["finish"]
            and row["done"] is True
            and type(row["first_event_tokens"]) is int
            and row["first_event_tokens"] == 1
            and type(row["events"]) is int
            and 2 <= row["events"] <= len(answer)
            and row["prompt_tokens"] == len(prompt)
            and all(type(t) is int and 0 <= t < 200058 for stream in (prompt, answer) for t in stream)
            and (
                hits is None
                if cap is None
                else (
                    len(answer) == cap
                    and receipt["finish"] == "length"
                    and type(hits) is int
                    and hits % 32 == 0
                    and 0 <= hits < len(prompt)
                )
            ),
            "Private stream drift",
        )
        start, first, last, end = (row[k] for k in ("start", "first", "last", "end"))
        check(
            all(positive(v) for v in (start, first, last, end))
            and start < first < last <= end
            and first - start == receipt["ttft"]
            and end - start == receipt["elapsed"]
            and (len(answer) - 1) / (last - first) == receipt["decode_tps"],
            "Inconsistent stream timing",
        )
    duration = max(r["end"] for r in raw) - min(r["start"] for r in raw)
    check(
        max(r["first"] for r in raw) < min(r["last"] for r in raw)
        and sum(r["completion_tokens"] for r in raw) / duration == data["aggregate_tps"],
        "Missing overlap or inconsistent throughput",
    )
    return raw


def recall(directory, record, seed, index, row, decode):
    phase = record["phase"]
    attempts = record["attempt"]
    check(
        type(record["index"]) is int
        and record["index"] == index
        and type(attempts) is int
        and 1 <= attempts <= 6,
        "Invalid retry count",
    )
    prompt = row["prompt_token_ids"]
    for attempt in range(attempts):
        if attempt:
            (row,) = private(
                directory,
                f"{phase}-recall-{attempt}",
                seed + 10000 * attempt,
                1,
                len(row["output_token_ids"]),
            )
            check(
                row["prompt_token_ids"] == prompt
                and row["cached_tokens"] >= (BASE - 32 if len(prompt) == BASE else BASE),
                "Changed recall retry",
            )
        codes = re.findall(r"(?<!\d)\d{6}(?!\d)", decode(row["output_token_ids"]))
        if attempt + 1 == attempts:
            check(codes and set(codes) == {CODES[index]}, "Missing or ambiguous final answer")
        else:
            check(not codes, "An explicit answer was retried")
    return row


def long_order(directory, kind, bus, decode):
    complete = read(directory / "complete.json")
    check(complete["profile"] == kind and complete["order"] == directory.name, "Wrong history order")
    records = {r["phase"]: r for r in complete["recalls"]}
    check(
        len(records) == len(complete["recalls"]) == (2 if kind == "chats" else 16), "Missing recall branches"
    )
    metrics = {}
    if kind == "chats":
        previous = []
        for i in (0, 1) if directory.name == "forward" else (1, 0):
            phase = f"cold-{i}"
            (cold,) = private(directory, phase, 1200 + i, 1, 32)
            check(len(cold["prompt_token_ids"]) == BASE and cold["cached_tokens"] == 0, "Cold chat hit")
            previous.append(recall(directory, records[phase], 1200 + i, i, cold, decode))
        check(
            previous[0]["prompt_token_ids"][:32] != previous[1]["prompt_token_ids"][:32], "Shared cold chats"
        )
        for turn, cap in enumerate((64, 64, 512)):
            phase = f"turn-{turn}"
            current = private(directory, phase, 1300 + turn, 2, cap)
            for old, new in zip(previous, current, strict=True):
                prior = old["prompt_token_ids"]
                check(
                    new["prompt_token_ids"][:-32] == prior + old["output_token_ids"]
                    and new["cached_tokens"] >= len(prior),
                    "Lost chat continuation",
                )
            metrics[phase] = stats([proof(directory, phase, 1300 + turn, 2)])
            previous = current
    else:
        (producer,) = private(directory, "producer", 1400, 1, 32)
        prefix = producer["prompt_token_ids"][:-512]
        check(len(prefix) == BASE and producer["cached_tokens"] == 0, "Invalid shared producer")
        recall(directory, records["producer"], 1400, 2, producer, decode)
        seen = set()
        for n in (1, 4):
            groups = []
            for repeat in range(3):
                phase = f"read-{n}-{repeat}"
                group = private(directory, phase, 1500 + repeat, n, 256)
                for i, row in enumerate(group):
                    seen.add(digest(row["prompt_token_ids"]))
                    check(
                        row["prompt_token_ids"][:-32] == prefix and row["cached_tokens"] == BASE,
                        "Shared prefix drift",
                    )
                    recall(directory, records[f"{phase}-r{i}"], 1500 + repeat, 2, row, decode)
                groups.append(proof(directory, phase, 1500 + repeat, n))
            metrics[f"read-{n}"] = stats(groups)
        check(len(seen) == 15, "Repeated shared branch")
    expected = {
        f"{key}-recall-{i}-private.json" for key, r in records.items() for i in range(1, r["attempt"])
    }
    check(expected == {p.name for p in directory.glob("*-recall-*-private.json")}, "Unreported retry")
    return dict(order=directory.name, retries=len(expected), metrics=metrics, memory=memory(directory, bus))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["sampler", "fusion", "chats", "shared"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--bus", required=True, help="Allocated card's private sysfs bus identifier")
    parser.add_argument("--tokenizer", type=Path, help="Locked Mini tokenizer.json for long histories")
    args = parser.parse_args()
    try:
        if args.study in ("sampler", "fusion"):
            reports = short(args.directory, args.bus, fusion=args.study == "fusion")
        else:
            decode = decoded(args.tokenizer)
            reports = [
                long_order(args.directory / order, args.study, args.bus, decode)
                for order in ("forward", "reverse")
            ]
        print(json.dumps(dict(study=args.study, orders=reports, merge_eligible=False), allow_nan=False))
    except Invalid as exc:
        raise SystemExit(str(exc)) from None
    except Exception:
        raise SystemExit("Missing, malformed or unreadable Mini evidence or tokenizer") from None


if __name__ == "__main__":
    main()
