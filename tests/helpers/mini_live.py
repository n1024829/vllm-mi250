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
from vllm_cdna2.models.inkling2_mini import mini_kv_dspark as joint
from vllm_cdna2.models.inkling2_mini import parity_check, spec_bench
from vllm_cdna2.models.mistral5_nano import mini_4k

MODEL = Path("/model")


def spread(values):
    data = list(values)
    return dict(n=len(data), median=median(data), minimum=min(data), maximum=max(data))


def preflight(out, *, tp=1):
    require(tp in (1, 2, 4, 8), "Expected TP1, TP2, TP4 or TP8")
    partition = os.getenv("SLURM_JOB_PARTITION")
    require(
        os.getenv("SLURM_JOB_ID")
        and partition in (("MI210", "MI250") if tp == 1 else ("MI250",))
        and (tp == 1 or os.getenv("SLURM_GPUS_ON_NODE") == str(tp)),
        "Run on one MI210 or MI250 Slurm allocation"
        if tp == 1
        else "Run on a two-, four- or eight-GPU MI250 allocation",
    )
    require(
        runtime.profile() == (True, None) and not os.getenv("VLLM_CDNA2_DSPARK_FUSION"),
        "Start with the default unfused profile",
    )
    import torch

    from vllm_cdna2.plugin import capability

    devices = capability(torch)
    if tp == 1:
        require(
            len(devices) == 1
            and devices[0]["supported"]
            and ("MI210" in devices[0]["name"] or "MI250" in devices[0]["name"])
            and runtime.check_version() == runtime.rocm_build(),
            "Expected one pinned MI210 or MI250 gfx90a",
        )
    else:
        require(
            len(devices) == tp
            and all(
                device["supported"]
                and "MI250" in device["name"]
                and device.get("arch") == "gfx90a"
                and device.get("bytes", 0) > 0
                for device in devices
            )
            and runtime.check_version() == runtime.rocm_build(),
            "Expected pinned MI250 gfx90a devices for every rank",
        )
    out.mkdir(parents=True)
    identity = mini_4k.check(MODEL)
    lock = dspark.verify_draft(MODEL)
    inventory = dict(
        job=os.environ["SLURM_JOB_ID"],
        device=devices[0],
        build=runtime.build_identity(),
        checkpoint=identity,
        mtp=lock["sha256"],
        revision=dspark.REVISION,
    )
    if tp != 1:
        inventory.update(tp=tp, devices=devices, allocation=dict(os.environ))
    save(out / "inventory.json", inventory)
    directory = out / "teacher"
    with serve.serving(mini_4k.trial(MODEL), directory):
        result = serve.decode_consistency(directory, list(range(2, 130)))
        require(not parity_check.scores(result), "Mini teacher or stream drift")
    return identity


def command(sampler, config=None, *, tp=1):
    require(tp in (1, 2, 4, 8), "Expected TP1, TP2, TP4 or TP8")
    if config is None:
        return serve.mini_dspark_command(sampler, 4096, bundled=True, tp=tp) + ["--generation-config", "vllm"]
    require(
        tp == 1 and config in ("mini-256k", "mini-shared-256k") and sampler == "probabilistic",
        "Wrong long profile",
    )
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


TP1_ONLY_ENV = (
    "VLLM_CDNA2_DSPARK_VARIANT",
    "VLLM_CDNA2_MINI_PROFILE",
    "VLLM_CDNA2_MINI_WIDTH",
    "VLLM_CDNA2_MINI_KV_DSPARK",
    "VLLM_CDNA2_MINI_INT8_KV",
    "VLLM_CDNA2_FUSION",
    "VLLM_CDNA2_DSPARK_FUSION",
    "VLLM_CDNA2_TRAFFIC",
    "VLLM_CDNA2_SLOT_DIAGNOSTIC",
    "VLLM_CDNA2_CHUNK_DIAGNOSTIC",
    "VLLM_CDNA2_LAYER_DIAGNOSTIC",
    "VLLM_CDNA2_UNSPLIT_DIAGNOSTIC",
    "VLLM_CDNA2_TEACHER_TILE_DIAGNOSTIC",
)


def strip_overrides(env, tp=1):
    """Keep TP>1 isolation runs free of TP1-only profile and diagnostic overrides."""
    if tp != 1:
        for key in TP1_ONLY_ENV:
            env.pop(key, None)
    return env


@contextmanager
def server(directory, identity, *, sampler="greedy", fusion=None, config=None, profile=False, tp=1):
    require(tp in (1, 2, 4, 8), "Expected TP1, TP2, TP4 or TP8")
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
        require(
            tp == 1 and fusion == "A" and sampler == "greedy" and config is None,
            "Wrong fusion profile",
        )
        env.update(VLLM_CDNA2_FUSION=fusion, VLLM_CDNA2_DSPARK_FUSION=fusion)
    strip_overrides(env, tp)
    argv = command(sampler, config, tp=tp)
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
        trial = dict(mini_4k.trial(MODEL), method="dspark", mtp=str(MODEL), tp=tp)
        formats = expert_formats(
            read(MODEL / "hf_quant_config.json"),
            catalog.models()[catalog.MINI]["config"]["text_config"]["num_hidden_layers"],
        )
        workers = serve.worker_evidence(trial, directory, formats, runtime.rocm_build())
        expected_joint = dict(
            target="bf16",
            sampler=sampler,
            rejection="standard",
            logits_shape=[4, 7, 200058] if sampler == "probabilistic" else None,
            bound=dict(full=8, local=40, conv=48, draft=3),
            layout=joint.layout("bf16", tp),
        )
        for rank, record in enumerate(workers):
            require(
                record["site_sha256"] == runtime.site_hash()
                and record["mini_fusion"] == fusion
                and record["fusion_enabled"] is bool(fusion)
                and record.get("dspark_fusion") == fusion
                and record["kv"] == "bfloat16",
                "Wrong Mini build or draft dispatch",
            )
            if tp == 1:
                require(
                    read(directory / "draft.json") == dspark.expected_dispatch(),
                    "Wrong Mini build or draft dispatch",
                )
            else:
                output = directory / f"rank-{rank}"
                require(
                    read(output / "draft.json") == dspark.expected_dispatch(),
                    "Wrong Mini build or draft dispatch",
                )
                receipt = dict(expected_joint, rank=rank, tp=tp, status="verified")
                require(
                    read(output / "joint.json") == json.loads(json.dumps(receipt)),
                    "Wrong per-rank KV or sampler receipt",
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
                "'draft_sample_method': 'probabilistic'" in text
                and all(record["kv"] == "bfloat16" for record in workers),
                "Missing live probabilistic worker",
            )
        needed = {}
        stream_paths = [directory] if tp == 1 else [directory / f"rank-{rank}" for rank in range(tp)]
        rank_needed = []
        for path in stream_paths:
            rows_needed = {}
            for row in rows(path / obs.WORKER):
                if (
                    row["phase"] != "startup"
                    and row["slots"]
                    and all(s["incoming"] == 7 for s in row["slots"])
                ):
                    width = str(8 * len(row["slots"]))
                    rows_needed[width] = rows_needed.get(width, 0) + 1
            rank_needed.append(rows_needed)
        require(
            rank_needed and all(item == rank_needed[0] for item in rank_needed[1:]),
            "Inconsistent per-rank draft graph widths",
        )
        needed = rank_needed[0]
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
    tp=1,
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
        directory, start, phase, items, result, seed, hits=hits, probe=drain, tp=tp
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
