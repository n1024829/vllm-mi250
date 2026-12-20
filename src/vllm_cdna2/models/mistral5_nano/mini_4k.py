"""Short target-only Mini regression in an isolated container. No timing claims."""

import math
import os
import time
import urllib.request

from vllm_cdna2 import catalog, isolation, runtime, serve
from vllm_cdna2.io import save
from vllm_cdna2.models.inkling2_mini import chunk_probe, parity_check
from vllm_cdna2.models.mistral5_nano.nano_full import require


def trial(model):
    return dict(
        runtime="plugin",
        checkpoint=str(model),
        shape=catalog.model_shape(catalog.models()[catalog.MINI]),
        tp=1,
        prefix_cache=False,
        api_validation=True,
        mode="eager",
    )


def check(model):
    require(not catalog.checkpoint_check(model, hash_weights=True), "Mini checkpoint mismatch")
    return catalog.checkpoint_identity(model)


def preflight(model):
    from vllm.entrypoints.common.cli_args import make_arg_parser, validate_parsed_serve_args
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    identity = check(model)
    for budget in (512, 1024):
        command = serve.serve_command(dict(trial(model), chunk_budget=budget))
        parsed = make_arg_parser(FlexibleArgumentParser()).parse_args(command[2:])
        validate_parsed_serve_args(parsed)
        require(
            parsed.max_model_len == 4096
            and parsed.tensor_parallel_size == 1
            and parsed.enforce_eager
            and parsed.max_num_batched_tokens == budget,
            "Mini CLI drift",
        )
    print("Verified Mini checkpoint and CLI", identity)
    print("Offline Mini draft inventory", draft_status(model))


def compare(before, after):
    require(
        set(before) == set(after) == {"decode", "left", "right", *(f"chunk-{i}" for i in range(7))},
        "Missing Mini inputs",
    )
    rows = []
    for name, ref in before.items():
        size = 1 if name.startswith("chunk-") else 16
        require(len(ref["token_ids"]) == len(after[name]["token_ids"]) == size, "Incomplete Mini response")
        rows.append(isolation.compare_continuations(name, ref, after[name]))
    require(all(row["verdict"] == "pass" for row in rows), "Mini default/untuned drift")
    return rows


def probe(model, out):
    with serve.serving(trial(model), out) as dispatch:
        require([w["rank"] for w in dispatch["workers"]] == [0], "Expected one Mini worker")
        decoded = serve.decode_consistency(out, list(range(2, 130)))
        require(not parity_check.scores(decoded) and decoded["stream_match"], "Mini stream or teacher drift")
        results = {"decode": decoded["generated"]}
        a, b = isolation.seeds(serve.prompt_tokens)
        pair = isolation.inputs(a, b, (65, 65))["AB"]
        singles = [serve.greedy_batch([x])[0] for x in pair]
        results.update(left=singles[0], right=singles[1])
        checks = []
        for order in ((0, 1), (1, 0)):
            batch = serve.greedy_batch([pair[i] for i in order])
            for i, actual in zip(order, batch, strict=True):
                checks.append(isolation.compare_continuations(f"{order}-{i}", singles[i], actual))
        prompts = chunk_probe.prompts()
        chunks = [serve.greedy_batch([x], max_tokens=1)[0] for x in prompts]
        batch = serve.greedy_batch(prompts, max_tokens=1)
        for i, (single, actual) in enumerate(zip(chunks, batch, strict=True)):
            results[f"chunk-{i}"] = single
            checks.append(isolation.compare_continuations(f"chunk-{i}", single, actual))
        save(out / "isolation.json", checks)
        save(out / "continuations.json", results)
        require(all(c["verdict"] == "pass" for c in checks), "Mini batch or chunk drift")
    return results


def draft_status(model):
    from vllm_cdna2.models.inkling2 import dspark

    if not (model / dspark.WEIGHT).exists():
        return "absent"
    try:
        return dspark.verify_draft(model)["sha256"]
    except (OSError, ValueError):
        return "invalid"


def metrics():
    from prometheus_client.parser import text_string_to_metric_families

    with urllib.request.urlopen(serve.ADDRESS + "/metrics", timeout=5) as response:
        text = response.read().decode()
    samples = [s for family in text_string_to_metric_families(text) for s in family.samples]
    result = {}
    for column in ("queue", "prefill"):
        key = "vllm:request_" + column + "_time_seconds"
        result[column] = tuple(
            sum(s.value for s in samples if s.name == key + tail) for tail in ("_count", "_sum")
        )
    return result


def stream(prompt, ref, tag):
    before = metrics()
    row = serve.stream_request(prompt, 8, tag)
    require(row["status"] == "pass" and row["output_token_ids"] == ref["token_ids"], "Mini stream drift")
    for _ in range(10):
        after = metrics()
        if all(after[k][0] > before[k][0] for k in before):
            break
        time.sleep(0.1)
    for key, (count, total) in before.items():
        delta = after[key][1] - total
        require(after[key][0] == count + 1 and math.isfinite(delta) and delta >= 0, "Ambiguous Mini metrics")
        row[key + "_s"] = delta
    row["elapsed_s"] = row["end"] - row["start"]
    require(row["ttft_s"] > 0 and row["tpot_s"] and row["tpot_s"] > 0, "Missing Mini client timing")
    return row


def boundary_probe(model, out, identity):
    lengths = (511, 512, 513, 767, 768, 769)
    controls = {}
    rows = []
    for budget in (512, 1024):
        with serve.serving(dict(trial(model), chunk_budget=budget), out / str(budget)) as dispatch:
            require([w["rank"] for w in dispatch["workers"]] == [0], "Expected one Mini worker")
            for size in lengths:
                prompts = [[i + 151] * size for i in range(3)]
                singles = [serve.greedy_batch([p], max_tokens=8)[0] for p in prompts]
                refs = controls.setdefault(size, singles)
                for order in (
                    singles,
                    serve.greedy_batch(prompts, max_tokens=8),
                    serve.greedy_batch(prompts[::-1], max_tokens=8)[::-1],
                ):
                    for ref, actual in zip(refs, order, strict=True):
                        require(
                            isolation.compare_continuations(str(size), ref, actual)["verdict"] == "pass",
                            "Mini batch or budget drift",
                        )
            for direction, sizes in (("up", lengths), ("down", lengths[::-1])):
                for size in sizes:
                    for i, ref in enumerate(controls[size]):
                        row = stream(ref["prompt_token_ids"], ref, f"{budget}-{direction}-{size}-{i}")
                        rows.append(dict(budget=budget, direction=direction, **row))
                    save(out / "streams.json", rows)
        require(catalog.checkpoint_identity(model) == identity, "Changed Mini checkpoint")
    save(out / "result.json", dict(stage="complete", streams=len(rows), dspark="deferred"))


def run(model, out, *, boundaries=False):
    require(
        os.environ.get("MINI_SESSION_ID") == out.name and not os.getenv("VLLM_CDNA2_NANO"),
        "Missing isolated Mini session",
    )
    from importlib.metadata import version

    import torch

    from vllm_cdna2.plugin import capability

    out.mkdir()
    devices = capability(torch)
    require(
        len(devices) == 1 and devices[0]["supported"] and version("vllm") == runtime.rocm_build(),
        "Expected one pinned gfx90a",
    )
    save(out / "device.json", devices)
    identity = check(model)
    if boundaries:
        os.environ["VLLM_CDNA2_PROFILE"] = "default"
        save(out / "inventory.json", dict(identity=identity, draft=draft_status(model)))
        try:
            boundary_probe(model, out, identity)
        except ValueError as exc:
            save(out / "result.json", dict(stage="rejected", failure=str(exc)))
        return
    reports = []
    for name in ("default", "untuned"):
        os.environ["VLLM_CDNA2_PROFILE"] = name
        require(
            runtime.profile().tuned == (name == "default") and runtime.profile().fusion is None,
            "Wrong Mini profile",
        )
        save(out / "progress.json", dict(profile=name, identity=identity))
        try:
            reports.append(probe(model, out / name))
        except ValueError as exc:
            save(out / "result.json", dict(stage="rejected", profile=name, failure=str(exc)))
            return
        require(catalog.checkpoint_identity(model) == identity, "Changed Mini checkpoint")
    try:
        rows = compare(*reports)
    except ValueError as exc:
        save(out / "result.json", dict(stage="rejected", failure=str(exc)))
        return
    save(
        out / "result.json",
        dict(stage="complete", revision=catalog.models()[catalog.MINI]["revision"], checks=rows),
    )
