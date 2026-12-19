"""Offline exercise of the isolated graph profile and its real proof-v2 checks."""

from contextlib import contextmanager
import json
from pathlib import PurePosixPath
from unittest.mock import patch

from cdna2 import dspark, serve, spec_bench, speculation
from cdna2.io import save
from cdna2.models import MINI, model_shape, models
from cdna2.runtime import runtime
from scripts.dspark_fake import Fake
from scripts.dspark_simulation import Simulation
from scripts.mi210.decode_trace import fake_trace


def simulate(root, method):
    """Profile only the last stream. All worker, graph and timing data are synthetic."""
    if method not in ("none", "dspark") or any(root.iterdir()):
        raise ValueError("Expected a fresh profile directory and an ordinary or DSpark arm")
    target = models()[MINI]
    trial = dict(checkpoint="/model", runtime="plugin", tp=1, mode="decode-graph", prefix_cache=False,
                 model=MINI, revision=target["revision"], shape=model_shape(target), image=runtime()["stock_image"],
                 build_sha256="synthetic", mini_expert_warps=2, draft_evidence_version=2, method=method)
    driver = Fake()
    driver.spec = method == "dspark"
    if driver.spec:
        trial["mtp"] = "/mtp"
    width, steps = (8, 64) if driver.spec else (1, 127)
    directory = root / "engine"
    log = directory / "logs/server.log"
    pending = 0
    profiling = False

    @contextmanager
    def server(cfg, out, *, engine, profile):
        if cfg != trial or out != directory or engine != 0 or profile is not True:
            raise ValueError("Unexpected synthetic profiler launch")
        log.parent.mkdir()
        log.touch()
        profiler = dict(profiler="torch", torch_profiler_dir="/capture/engine/traces", ignore_frontend=True,
                        torch_profiler_with_stack=False, torch_profiler_dump_cuda_time_total=False,
                        torch_profiler_use_gzip=False)
        # Validate the Linux container path even when exercising this on Windows.
        with patch.object(speculation, "Path", PurePosixPath):
            command = serve.serve_command(cfg)
        save(out / "server-command.json", command + ["--profiler-config", json.dumps(profiler)])
        if driver.spec:
            save(out / "draft.json", dspark.expected_dispatch())
            driver.simulation = Simulation(out, cfg["mode"])
        worker = dict(rank=0, rocr="0", method=method, vllm=runtime()["vllm"] + "+synthetic", device_name="synthetic MI210",
                      formats=["nvfp4"]*20 + ["mxfp8"]*4, visits=[1]*6 + [3]*12 + [1]*6, loop_passes=3,
                      model="cdna2.mini", experts="cdna2_inkling.moe", activation="nvfp4/mxfp8", kv="bfloat16",
                      fusion_enabled=False, site_sha256="synthetic")
        save(out / "worker-0.json", worker)
        yield dict(method=method, engine=engine, prefix_cache=False, mode_requested=cfg["mode"],
                   device_name=worker["device_name"], workers=[worker])

    def recovery(out):
        driver.recovery(out)
        # Seven 16-token recoveries and one 9-token suffix, all at stride two.
        driver.requests, driver.steps, driver.accepts = 8, 7*8 + 4, 7*7 + 4
        return [ids for _, ids in spec_bench.checked_recovery(out)]

    def stream(tokens, length, case):
        nonlocal pending
        if profiling != (case == "0-4") or length != 128 or len(tokens) != 1024:
            raise ValueError("Unexpected synthetic capture window")
        ids = [42] * length
        if driver.spec:
            driver.simulation.visit([(tokens, ids, length, "length")], stride=2)
        pending += steps
        driver.requests += 1
        driver.steps += steps
        driver.accepts += length - 1 - steps
        # Use the same one-second phase increments as Fake.snapshot.
        start = 3 * driver.requests
        return dict(status="pass", done=True, finish_reason="length", prompt_token_ids=tokens,
                    input_tokens=len(tokens), output_tokens=length, output_token_ids=ids, token_events=steps+1,
                    start=start, first=start+1, last=start+2, end=start+2.01, ttft_s=1., tpot_s=1/127,
                    error=None, first_event_tokens=1)

    def drain():
        nonlocal pending
        # Separate the warmups, first four blocks and captured fifth block.
        with log.open("a", encoding="utf8") as stream:
            stream.write(f"| {width} | {width} | 0 | FULL | {pending} |\n")
        pending = 0

    def call(endpoint, body, **kwargs):
        nonlocal profiling
        if (endpoint == "/start_profile" and not profiling and not pending
                and body == dict(profile_prefix="decode", delay_iterations=3)):
            profiling = True
        elif endpoint == "/stop_profile" and profiling and pending == steps and body == {}:
            profiling = False
            fake_trace(directory, method, steps)
        else:
            raise ValueError("Unexpected synthetic profiler request")

    sample = dict(hbm_devices=[dict(bus="fake", used_bytes=60 * 2**30)])
    with (patch("subprocess.Popen", side_effect=AssertionError("No subprocess in rehearsal")),
          patch("socket.socket", side_effect=AssertionError("No network in rehearsal")),
          patch.multiple(serve, serving=server, call=call, stream_request=stream,
                         prompt_tokens=lambda text: [sum(map(ord, text))]),
          patch.multiple(spec_bench, probes=recovery, drain_graph_stats=drain, scrape=driver.snapshot),
          patch.object(spec_bench.telemetry, "snapshot", return_value=sample)):
        spec_bench.measure(trial, directory, 0, 5, False, profile_decode=True)
    return trial
