"""Repeat the ten capped 256K turns on a fresh loopback server. Never start a server."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import urllib.request

from cdna2 import serve, spec_bench, telemetry
from cdna2.io import digest, read, rows as read_rows
from cdna2.mini_kv_dspark import SHARED_WINDOW
from scripts import dspark_device, mini_dspark_bench as bench, mini_study as study
from scripts.dspark_pair import require
from scripts.mi210.long_cache import NEEDLES, answer


def cohorts(inputs):
    require(digest(inputs) == study.INPUTS, "Changed shared-prefix fixtures")
    for group, seed in enumerate(study.SEEDS["long"]):
        first = 1 + 5 * group
        turns = inputs["turns"][first:first+5]
        for suffixes in (turns[:1], turns[1:]):
            yield group, seed, [dict(input_ids=inputs["history"] + s, max_tokens=256) for s in suffixes]


def retrieve(inputs, tokenizer):
    checks = []
    for label, expected in zip(("amber", "cobalt", "jade", "amber"), (0, 262144, 262144, 262624), strict=True):
        prompt = inputs["history"] + inputs["needles"][label]
        body = bench.request(dict(input_ids=prompt, max_tokens=256), 7)
        req = urllib.request.Request(serve.ADDRESS + "/v1/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        start = time.perf_counter()
        with urllib.request.urlopen(req, timeout=6600 if not checks else 300) as response:
            row = dspark_device.parse(response, start, report_cache=True)
        require(row["prompt_token_ids"] == prompt and row["prompt_tokens"] == len(prompt)
                and row["cached_tokens"] == expected and row["completion_tokens"] == len(row["output_token_ids"]),
                "Wrong retrieval prompt, usage or prefix hit")
        visible, _ = answer(tokenizer, dict(token_ids=row["output_token_ids"], finish_reason=row["finish"]))
        require(visible == NEEDLES[label], "Failed natural retrieval: " + label)
        checks.append(dict(label=label, hits=expected, ttft_s=row["first"]-start))
    return checks


def counters():
    with urllib.request.urlopen(serve.ADDRESS + "/metrics", timeout=15) as response:
        text = response.read().decode()
    preemptions, = [float(line.split()[-1]) for line in text.splitlines()
                    if line.startswith("vllm:num_preemptions_total{")]
    require(preemptions == 0, "Preemption on shared-prefix server")
    return spec_bench.metrics(text, True)


def check(inputs, tokenizer):
    groups = list(cohorts(inputs))
    model, = serve.call("/v1/models")["data"]
    require(model["id"] == serve.MODEL and model["max_model_len"] == SHARED_WINDOW, "Wrong Mini server")
    checks = retrieve(inputs, tokenizer)
    # As in the qualification, warm a distinct 512-token branch before timing.
    bench.batch([dict(input_ids=inputs["history"] + inputs["turns"][0], max_tokens=256)], 121700, hits=262144)
    batches = []
    for group, seed, items in groups:
        before = counters()
        rows = bench.batch(items, seed, hits=262144)
        stats = spec_bench.delta(before, counters(), len(items), True)
        duration = max(r["end"] for r in rows) - min(r["start"] for r in rows)
        requests = [dict(tokens=r["completion_tokens"], finish=r["finish"], ttft=r["first"]-r["start"],
                         elapsed=r["end"]-r["start"], decode_tps=(r["completion_tokens"]-1)/(r["last"]-r["first"]))
                    for r in rows]
        batches.append(dict(group=group, seed=seed, clients=len(items), counters=stats, expected_hits=262144,
                            aggregate_tps=sum(r["tokens"] for r in requests)/duration, requests=requests))
    study.validate_batches("long", batches)
    metrics = study.summarize(batches)
    metrics["4"]["slowest_tps"] = min(r["decode_tps"] for b in batches if b["clients"] == 4 for r in b["requests"])
    return dict(retrieval=checks, metrics=metrics, batches=batches)


def live(inputs, tokenizer):
    with TemporaryDirectory(prefix="mini-shared-") as temp:
        with spec_bench.memory(Path(temp)):
            report = check(inputs, tokenizer)
        devices = telemetry.summarize(read_rows(Path(temp) / "hbm.jsonl"))
    # Keep timing evidence even if the client cannot see the GPU's Linux sysfs counters.
    return dict(report, hbm_devices=devices)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", type=Path)
    cli.add_argument("--live", type=Path, metavar="TOKENIZER_JSON", help="Send requests to 127.0.0.1:18080")
    args = cli.parse_args()
    inputs = read(args.inputs)
    if args.live:
        from tokenizers import Tokenizer
        print(json.dumps(live(inputs, Tokenizer.from_file(str(args.live))), indent=2))
    else:
        print(json.dumps([dict(group=g, seed=s, clients=len(items), prompt=len(items[0]["input_ids"]))
                          for g, s, items in cohorts(inputs)], indent=2))
