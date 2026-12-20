"""Build independent Mini scores from publisher-side logits. Never imports the candidate."""

import argparse
import heapq
import json
import math
import re
from functools import cache
from pathlib import Path

from vllm_cdna2.catalog import MINI, models
from vllm_cdna2.io import digest, read, save, sha


def recipe():
    item = models()[MINI]
    return {
        "revision": item["revision"],
        "loop_passes": 3,
        "tokenizer_sha256": next(x["sha256"] for x in item["files"] if x["name"] == "tokenizer.json"),
        "activation": "nvfp4-fouroversix-mae+mxfp8-nearest",
    }


def validate_origin(data, *, allow_diagnostic=False):
    if data.get("schema_version") != 1 or any(data.get(k) != v for k, v in recipe().items()):
        raise ValueError("Reference revision, tokenizer, passes or activation recipe mismatch")
    name = data.get("implementation")
    diagnostic = allow_diagnostic and data.get("diagnostic") is True
    if (
        not isinstance(name, str)
        or not name.strip()
        or (not diagnostic and data.get("independent") is not True)
        or re.search(r"vllm|cdna2|candidate|simulation|mock|synthetic", name, re.I)
        or not isinstance(data.get("source_sha256"), str)
        or not re.fullmatch("[0-9a-f]{64}", data["source_sha256"])
    ):
        raise ValueError("Identify the independent source and its SHA-256")


@cache
def vocab_size():
    return models()[MINI]["config"]["text_config"]["unpadded_vocab_size"]


def check_ids(ids):
    vocab = vocab_size()
    if (
        not isinstance(ids, list)
        or not 2 <= len(ids) <= 4095
        or any(type(x) is not int or not 0 <= x < vocab for x in ids)
    ):
        raise ValueError("Expected unpadded Mini token IDs within the serving context")


def score_logits(values, target):
    if (
        not 0 <= target < len(values)
        or len(values) < 2
        or not all(type(x) in (float, int) and math.isfinite(x) for x in values)
    ):
        raise ValueError("Invalid reference logits")
    top = heapq.nlargest(8, range(len(values)), key=values.__getitem__)
    peak = values[top[0]]
    normalizer = math.log(math.fsum(math.exp(v - peak) for v in values))

    def score(i):
        return values[i] - peak - normalizer

    return score(target), [[i, score(i)] for i in top]


def validate(data, *, allow_diagnostic=False):
    validate_origin(data, allow_diagnostic=allow_diagnostic)
    if data.get("diagnostic") and not allow_diagnostic:
        raise ValueError("Diagnostic scores cannot qualify a serving configuration")
    seen = set()
    if not data.get("cases"):
        raise ValueError("Empty reference")
    for case in data["cases"]:
        name = case["id"]
        if not isinstance(name, str) or not name.strip() or name in seen:
            raise ValueError("Invalid or duplicate reference case")
        seen.add(name)
        ids = case["token_ids"]
        check_ids(ids)
        if "greedy_token_ids" in case:
            continuation = case["greedy_token_ids"]
            if not isinstance(continuation, list) or not continuation or len(ids) + len(continuation) > 4096:
                raise ValueError("Invalid greedy continuation length")
            check_ids([ids[-1], *continuation])
        refs = case["target_logprobs"]
        tops = case["top"]
        if len(refs) != len(ids) - 1 or len(tops) != len(refs):
            raise ValueError("Reference must cover every target position")
        for token, score, top in zip(ids[1:], refs, tops, strict=True):
            check_ids([i for i, _ in top])
            if (
                not 2 <= len(top) <= 8
                or len(dict(top)) != len(top)
                or any(
                    type(v) not in (float, int) or not math.isfinite(v) or v > 0
                    for v in [score, *(p for _, p in top)]
                )
                or any(a[1] < b[1] for a, b in zip(top, top[1:]))
                or abs(dict(top).get(token, score) - score) > 1e-6
                or (token not in dict(top) and score > top[-1][1])
                or math.fsum(math.exp(p) for _, p in top) > 1.00001
            ):
                raise ValueError("Invalid target or top-candidate distribution")
    return data


def build(origin, logits):
    validate_origin(origin)
    vocab = vocab_size()
    cases = []
    # One ordered row per token avoids retaining the full sequence-by-vocabulary tensor.
    with logits.open(encoding="utf-8") as stream:
        for item in origin["cases"]:
            ids = item["token_ids"]
            check_ids(ids)
            scores, tops = [], []
            for position, token in enumerate(ids[1:], 1):
                row = json.loads(stream.readline())
                if (
                    row["id"] != item["id"]
                    or row["position"] != position
                    or type(row["position"]) is not int
                    or row["prefix"] != ids[:position]
                    or any(type(i) is not int for i in row["prefix"])
                    or not isinstance(row["logits"], list)
                    or len(row["logits"]) != vocab
                ):
                    raise ValueError("Wrong sequence, position or vocabulary in reference logits")
                score, top = score_logits(row["logits"], token)
                scores.append(score)
                tops.append(top)
            cases.append(
                {
                    "id": item["id"],
                    "token_ids": ids,
                    "target_logprobs": scores,
                    "top": tops,
                    **({"greedy_token_ids": item["greedy_token_ids"]} if "greedy_token_ids" in item else {}),
                }
            )
        if any(line.strip() for line in stream):
            raise ValueError("Unexpected extra reference logits")
    return validate(dict(origin, cases=cases, logits_sha256=sha(logits)))


def greedy_hash(cases):
    return digest([{key: c[key] for key in ("id", "token_ids", "greedy_token_ids")} for c in cases])


def reviewed(data):
    """Structural gate. A reviewer must still authenticate the external source and fixtures."""
    validate(data)
    review = data.get("review", {})
    if (
        not all(
            isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v)
            for v in (
                data.get("logits_sha256"),
                review.get("calibration_sha256"),
                review.get("producer_sha256"),
                review.get("greedy_sha256"),
            )
        )
        or review["producer_sha256"] != data["source_sha256"]
        or not isinstance(review.get("reviewer"), str)
        or not review["reviewer"].strip()
        or review.get("head") != "fp32"
        or review.get("eos") != 200006
        or review.get("vocab") != vocab_size()
        or review.get("calibrated") is not True
    ):
        raise ValueError("Missing independent calibration, head, EOS or origin review")
    sequences = set()
    for case in data["cases"]:
        seq = tuple(case["token_ids"])
        greedy = case.get("greedy_token_ids")
        if not greedy or 200006 in greedy[:-1] or seq in sequences:
            raise ValueError("Missing greedy IDs, duplicate sequence or continuation beyond EOS")
        sequences.add(seq)
    if greedy_hash(data["cases"]) != review["greedy_sha256"]:
        raise ValueError("Greedy evidence hash changed")
    if not {(149917, 151666, 150080, 260), (302, 149910, 149876, 158897)} < sequences:
        raise ValueError("Require both historical inputs and a disjoint held-out sequence")
    return data


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("metadata", type=Path)
    cli.add_argument("--logits", type=Path)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    data = read(args.metadata)
    if args.logits and args.output:
        save(args.output, reviewed(build(data, args.logits)))
        print(sha(args.output))
    elif args.logits or args.output:
        cli.error("Supply both --logits and --output to build a reference")
    else:
        reviewed(data)
        print(sha(args.metadata))


if __name__ == "__main__":
    main()
