"""Short target-only Mini regression in an isolated container. No timing claims."""

import os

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
    command = serve.serve_command(trial(model))
    parsed = make_arg_parser(FlexibleArgumentParser()).parse_args(command[2:])
    validate_parsed_serve_args(parsed)
    require(
        parsed.max_model_len == 4096 and parsed.tensor_parallel_size == 1 and parsed.enforce_eager,
        "Mini CLI drift",
    )
    print("Verified Mini checkpoint and CLI", identity)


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


def run(model, out):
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
