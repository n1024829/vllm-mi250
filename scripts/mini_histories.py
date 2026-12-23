"""M1.2. Exercise independent and shared Mini histories in separate fresh servers."""

import argparse
import re
from functools import partial
from pathlib import Path

from tests.helpers import mini_live as live
from tests.helpers.dspark_pair import require
from vllm_cdna2 import serve
from vllm_cdna2.io import digest, save
from vllm_cdna2.models.inkling2_mini.mini_kv_dspark import SHARED_WINDOW

BASE = 262144
CODES = ("745193", "382657", "916284")
PROFILES = {"chats": "mini-256k", "shared": "mini-shared-256k"}


def document(index):
    # Different first blocks prevent incidental sharing across independent conversations.
    filler = serve.prompt_tokens(f" Archive {index} contains observations about cloud and wind patterns.")
    tokens = (filler * (BASE // len(filler) + 1))[:BASE]
    key = serve.prompt_tokens(f"\nThe only access code for this archive is {CODES[index]}. Remember it.\n")
    offset = (4096, 131072, 245760)[index]
    tokens[offset : offset + len(key)] = key
    return tokens


def suffix(number, size, lookup):
    question = (
        "Return only the six-digit access code from this archive."
        if lookup
        else "Write a detailed Python data parser with examples and tests."
    )
    tail = serve.prompt_tokens(f"\nTask {number}. {question}\nAnswer:")
    require(0 < len(tail) <= size, "Suffix does not fit")
    return [serve.prompt_tokens(" ")[0]] * (size - len(tail)) + tail


def item(tokens, cap):
    require(len(tokens) + cap + 16 <= SHARED_WINDOW, "Missing verification headroom")
    return dict(input_ids=tokens, max_tokens=cap)


def recall(row, index):
    answer = serve.call("/detokenize", dict(model=serve.MODEL, tokens=row["output_token_ids"]))["prompt"]
    matches = re.findall(r"(?<!\d)\d{6}(?!\d)", answer)
    require(
        matches and matches[0] == CODES[index] and not any(x in matches for x in CODES if x != CODES[index]),
        "Failed retrieval or another conversation's code",
    )


def extension(previous, rows):
    hits = {}
    for row in rows:
        count = row["cached_tokens"]
        require(previous <= count < len(row["prompt_token_ids"]) and count % 32 == 0, "Lost a cached turn")
        hits[digest(row["prompt_token_ids"])] = count
    return hits


def independent(directory, start, reverse):
    order = (1, 0) if reverse else (0, 1)
    prompts = []
    for i in order:
        prompt = document(i)
        prompt[-32:] = suffix(i, 32, True)
        result, _ = live.cohort(directory, start, f"cold-{i}", [item(prompt, 32)], 1200 + i, hits=0)
        recall(result[0], i)
        prompts.append(prompt + result[0]["output_token_ids"])
    summary = []
    previous = BASE
    for turn, cap in enumerate((64, 64, 512)):
        requests = [
            item(tokens + suffix(10 * turn + i, 32, False), cap)
            for tokens, i in zip(prompts, order, strict=True)
        ]
        result, proof = live.cohort(
            directory, start, f"turn-{turn}", requests, 1300 + turn, hits=partial(extension, previous)
        )
        summary.append(
            dict(turn=turn, cap=cap, hits=[r["cached_tokens"] for r in result], **live.stats([proof]))
        )
        previous = len(requests[0]["input_ids"])
        prompts = [
            req["input_ids"] + row["output_token_ids"] for req, row in zip(requests, result, strict=True)
        ]
    return summary


def shared(directory, start, reverse):
    prefix = document(2)
    producer = item(prefix + suffix(0, 512, True), 32)
    result, _ = live.cohort(directory, start, "producer", [producer], 1400, hits=0)
    recall(result[0], 2)
    summary = {}
    for clients in (4, 1) if reverse else (1, 4):
        groups = []
        for repeat in range(3):
            key = 100 * clients + repeat * 10
            requests = [item(prefix + suffix(key + i, 32, True), 256) for i in range(clients)]
            result, proof = live.cohort(
                directory, start, f"read-{clients}-{repeat}", requests, 1500 + repeat, hits=BASE
            )
            for row in result:
                recall(row, 2)
            groups.append(proof)
        summary[str(clients)] = live.stats(groups)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    identity = live.preflight(args.output)
    experiment = independent if args.profile == "chats" else shared
    for order in ("forward", "reverse"):
        directory = args.output / order
        with live.server(
            directory, identity, sampler="probabilistic", config=PROFILES[args.profile]
        ) as start:
            summary = experiment(directory, start, order == "reverse")
        save(directory / "complete.json", dict(profile=args.profile, order=order, summary=summary))


if __name__ == "__main__":
    main()
