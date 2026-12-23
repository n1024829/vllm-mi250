"""One allocated gfx90a, installed wheel and bundled Mini. No device imports on the CPU."""

import json
import os
import signal
import socket
import subprocess
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from statistics import median
from threading import Barrier

from tests.helpers import dspark_device, dspark_pair, mini_dspark_bench
from tests.helpers.dspark_pair import require
from vllm_cdna2 import catalog, runtime, serve, telemetry
from vllm_cdna2.io import digest, read, rows, save
from vllm_cdna2.models.inkling2 import dspark
from vllm_cdna2.models.inkling2.precision import expert_formats
from vllm_cdna2.models.inkling2_mini import dspark_observe as obs
from vllm_cdna2.models.inkling2_mini import parity_check, spec_bench
from vllm_cdna2.models.mistral5_nano import mini_4k

MODEL = Path("/model")


def spread(values):
    data = list(values)
    return dict(n=len(data), median=median(data), minimum=min(data), maximum=max(data))


def preflight(out):
    require(
        os.getenv("SLURM_JOB_ID") and os.getenv("SLURM_JOB_PARTITION") in ("MI210", "MI250"),
        "Run on one MI210 or MI250 Slurm allocation",
    )
    require(
        runtime.profile() == (True, None) and not os.getenv("VLLM_CDNA2_DSPARK_FUSION"),
        "Start with the default unfused profile",
    )
    import torch

    from vllm_cdna2.plugin import capability

    devices = capability(torch)
    require(
        len(devices) == 1
        and devices[0]["supported"]
        and ("MI210" in devices[0]["name"] or "MI250" in devices[0]["name"])
        and runtime.check_version() == runtime.rocm_build(),
        "Expected one pinned MI210 or MI250 gfx90a",
    )
    out.mkdir(parents=True)
    identity = mini_4k.check(MODEL)
    lock = dspark.verify_draft(MODEL)
    save(
        out / "inventory.json",
        dict(
            job=os.environ["SLURM_JOB_ID"],
            device=devices[0],
            build=runtime.build_identity(),
            checkpoint=identity,
            mtp=lock["sha256"],
            revision=dspark.REVISION,
        ),
    )
    directory = out / "teacher"
    with serve.serving(mini_4k.trial(MODEL), directory):
        result = serve.decode_consistency(directory, list(range(2, 130)))
        require(not parity_check.scores(result), "Mini teacher or stream drift")
    return identity


def command(sampler, config=None):
    if config is None:
        return serve.mini_dspark_command(sampler, 4096, bundled=True) + ["--generation-config", "vllm"]
    require(config in ("mini-256k", "mini-shared-256k") and sampler == "probabilistic", "Wrong long profile")
    return [
        "vllm",
        "serve",
        str(MODEL),
        "--config",
        f"configs/{config}.yaml",
        "--served-model-name",
        serve.MODEL,
        "--port",
        "18080",
        "--cudagraph-metrics",
    ]


@contextmanager
def process(directory, argv, env):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 18080))
    log = directory / "server.log"
    with log.open("x", encoding="utf8") as stream:
        child = subprocess.Popen(
            argv, env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            deadline = time.monotonic() + 900
            while True:
                require(
                    child.poll() is None and time.monotonic() < deadline, "Mini startup failed or timed out"
                )
                try:
                    serve.call("/health", timeout=2)
                    break
                except (OSError, ValueError):
                    time.sleep(2)
            yield log
        finally:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()


@contextmanager
def server(directory, identity, *, sampler="greedy", fusion=None, config=None, profile=False):
    directory.mkdir()
    start = uuid.uuid4().hex
    obs.arm_native(directory, start)
    dspark_pair.mark(directory, start, "startup")
    env = dict(
        os.environ,
        VLLM_CDNA2_ENABLE="1",
        VLLM_PLUGINS="vllm_cdna2",
        VLLM_USE_RUST_FRONTEND="0",
        VLLM_CDNA2_EVIDENCE_DIR=str(directory.resolve()),
        VLLM_SERVER_DEV_MODE="1",
        HF_HUB_OFFLINE="1",
        VLLM_NO_USAGE_STATS="1",
        VLLM_ROCM_USE_AITER="0",
    )
    if fusion:
        require(fusion == "A" and sampler == "greedy" and config is None, "Wrong fusion profile")
        env.update(VLLM_CDNA2_FUSION=fusion, VLLM_CDNA2_DSPARK_FUSION=fusion)
    argv = command(sampler, config)
    if profile:
        traces = directory.resolve() / "traces"
        traces.mkdir()
        argv.extend(
            [
                "--profiler-config",
                json.dumps(
                    dict(
                        profiler="torch",
                        torch_profiler_dir=str(traces),
                        ignore_frontend=True,
                        torch_profiler_with_stack=False,
                        torch_profiler_use_gzip=False,
                    )
                ),
            ]
        )
    save(directory / "command.json", argv)
    with process(directory, argv, env) as log, spec_bench.memory(directory):
        trial = dict(mini_4k.trial(MODEL), method="dspark", mtp=str(MODEL))
        formats = expert_formats(
            read(MODEL / "hf_quant_config.json"),
            catalog.models()[catalog.MINI]["config"]["text_config"]["num_hidden_layers"],
        )
        (worker,) = serve.worker_evidence(trial, directory, formats, runtime.rocm_build())
        require(
            worker["site_sha256"] == runtime.site_hash()
            and worker["mini_fusion"] == fusion
            and worker["fusion_enabled"] is bool(fusion)
            and worker.get("dspark_fusion") == fusion
            and read(directory / "draft.json") == dspark.expected_dispatch(),
            "Wrong Mini build or draft dispatch",
        )
        yield start
        spec_bench.drain_graph_stats()
        text = log.read_text(encoding="utf8", errors="replace")
        counts = serve.graph_counts(text)
        if sampler == "probabilistic":
            # vLLM configures only the vllm logger, so vllm_cdna2 INFO lines are
            # suppressed. Verify the parsed worker config and BF16 worker evidence;
            # the runtime enforces cache bindings on the first live proposal.
            require(
                "'draft_sample_method': 'probabilistic'" in text and worker["kv"] == "bfloat16",
                "Missing live probabilistic worker",
            )
        needed = {}
        for row in rows(directory / obs.WORKER):
            if row["phase"] != "startup" and row["slots"] and all(s["incoming"] == 7 for s in row["slots"]):
                width = str(8 * len(row["slots"]))
                needed[width] = needed.get(width, 0) + 1
        save(directory / "graphs.json", counts)
        require(
            needed and all(counts.get(width, 0) >= count for width, count in needed.items()),
            "Missing target FULL replay counts",
        )
    hbm = rows(directory / "hbm.jsonl")
    memory = telemetry.summarize(hbm)
    require(
        hbm
        and memory
        and all(
            row["samples"] > 0
            and isinstance(row["sampled_peak_bytes"], int)
            and row["sampled_peak_bytes"] > 0
            for row in memory
        ),
        "Incomplete memory telemetry",
    )
    save(directory / "memory.json", memory)
    require(catalog.checkpoint_identity(MODEL) == identity, "Changed Mini snapshot")


def cohort(
    directory,
    start,
    phase,
    items,
    seed,
    *,
    sampled=True,
    fixed=True,
    hits=None,
    drain=False,
):
    """Record ordinary HTTP arrivals, then verify owner, graph and committed-stream receipts."""
    dspark_pair.mark(directory, start, phase)
    barrier = Barrier(len(items), timeout=60)

    def send(item):
        body = mini_dspark_bench.request(item, seed, fixed=fixed)
        if not sampled:
            body["temperature"] = 0
        req = urllib.request.Request(
            serve.ADDRESS + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        barrier.wait()
        begin = time.perf_counter()
        with urllib.request.urlopen(req, timeout=6600 if hits == 0 else 600) as response:
            row = dspark_device.parse(response, begin, report_cache=hits is not None)
        if not callable(hits):
            require(row.get("cached_tokens") == hits, "Unexpected cached prefix")
        if fixed:
            ids = row["output_token_ids"]
            require(
                row["finish"] == "length"
                and len(ids) == row["completion_tokens"] == item["max_tokens"]
                and row["prompt_token_ids"] == item["input_ids"]
                and row["prompt_tokens"] == len(item["input_ids"])
                and row["first_event_tokens"] == 1
                and row["last"] > row["first"] > begin
                and all(type(t) is int and 0 <= t < 200058 for t in ids),
                "Incomplete fixed stream",
            )
        else:
            dspark_pair.stream(item, row)
        return row

    with ThreadPoolExecutor(max_workers=len(items)) as pool:
        result = list(pool.map(send, items))
    obs.wait_for_returns(directory, phase, native_size=len(items))
    save(directory / f"{phase}-private.json", result)
    require(max(r["first"] for r in result) < min(r["last"] for r in result), "No shared decode interval")
    if callable(hits):
        hits = hits(result)
    proof = mini_dspark_bench.verify_streams(
        directory, start, phase, items, result, seed, hits=hits, probe=drain
    )
    save(directory / f"{phase}.json", proof)
    return result, proof


def stats(groups):
    requests = [row for group in groups for row in group["requests"]]
    return dict(
        ttft_s=spread(r["ttft"] for r in requests),
        elapsed_s=spread(r["elapsed"] for r in requests),
        decode_tps=spread(r["decode_tps"] for r in requests),
        aggregate_tps=spread(g["aggregate_tps"] for g in groups),
        stops=sum(r["finish"] == "stop" for r in requests),
        requests=len(requests),
    )


def signature(proof):
    return digest([(r["prompt"], r["output"], r["finish"], r["tokens"]) for r in proof["requests"]])
