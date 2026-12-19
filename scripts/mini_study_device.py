"""Inside-container adapter for a separately authorised supervisor. No provider or VM commands."""
from contextlib import contextmanager, ExitStack
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import urllib.request

from cdna2 import dspark, dspark_observe, serve, spec_bench, telemetry
from cdna2.io import digest, read, rows, save
from cdna2.models import checkpoint_check
from cdna2.precision import expert_formats
from cdna2.runtime import check_version, verified_site
from scripts import dspark_device, dspark_pair, mini_dspark_bench as bench
from scripts.dspark_pair import require
from scripts.mi210.long_cache import answer, NEEDLES
from scripts.mini_kv_plan import check_worker
from scripts.mini_study_driver import Protocol, recovery


class Device(Protocol):
    synthetic = False
    process = None
    stack = None

    @contextmanager
    def limit(self, deadline):
        def expire(*_):
            if self.process and self.process.poll() is None:
                os.killpg(self.process.pid, signal.SIGTERM)
            raise TimeoutError("Study stage expired")
        previous = signal.signal(signal.SIGALRM, expire)
        try:
            signal.setitimer(signal.ITIMER_REAL, max(.001, deadline-time.time()))
            yield
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)

    def close(self):
        try:
            if self.process and self.process.poll() is None:
                os.killpg(self.process.pid, signal.SIGTERM)
                try:
                    self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(self.process.pid, signal.SIGKILL)
                    self.process.wait(timeout=10)
        finally:
            self.process = None
            if self.stack:
                self.stack.close()
                self.stack = None

    def server_path(self, site):
        return str(site)

    def open(self):
        cfg, out = self.settings, self.directory.resolve()
        site = Path(cfg["site"]).resolve()
        require(verified_site(site) == cfg["site_sha256"], "Changed plugin")
        self.stack = ExitStack()
        self.stack.enter_context(spec_bench.memory(out))
        self.log = out/"server.log"
        stream = self.stack.enter_context(self.log.open("xb"))
        env = {k: v for k, v in os.environ.items() if not k.startswith(("CDNA2_", "VLLM_"))}
        env.update(cfg["env"])
        env.update(PYTHONPATH=self.server_path(site), CDNA2_EVIDENCE_DIR=str(out), ROCR_VISIBLE_DEVICES="0",
                   TRITON_CACHE_DIR=str(out/"triton"), VLLM_CACHE_ROOT=str(out/"vllm"),
                   TORCHINDUCTOR_CACHE_DIR=str(out/"inductor"))
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", 18080))
        save(out/"command.json", cfg["argv"])
        self.process = subprocess.Popen(cfg["argv"], cwd=out, env=env, stdout=stream,
                                        stderr=subprocess.STDOUT, start_new_session=True)
        start = time.monotonic()
        while self.process.poll() is None:
            try:
                serve.call("/health", timeout=2)
                break
            except (OSError, ValueError):
                if time.monotonic()-start > 480:
                    raise TimeoutError("Server startup deadline")
                time.sleep(2)
        else:
            raise ValueError("Server exited before readiness")
        save(out/"startup.json", dict(seconds=time.monotonic()-start, site=cfg["site_sha256"]))

    def phase(self, name):
        start = read(self.directory/dspark_observe.MARKER)["start_id"]
        dspark_pair.mark(self.directory, start, name)

    def admit(self, *, diagnostic=False):
        out, cfg = self.directory, self.settings
        worker = read(out/"worker-0.json")
        ordinary = self.config.endswith("/ordinary")
        require(not diagnostic or ordinary, "Diagnostic requires ordinary KV")
        require("MI210" in worker["device_name"] and worker["rocr"] == "0"
                and len(list(out.glob("worker-*.json"))) == 1, "Wrong worker or device")
        info = serve.call("/server_info?config_format=json")["vllm_config"]
        cache, scheduler = info["cache_config"], info["scheduler_config"]
        self.capacity = cache["kv_cache_size_tokens"]
        require(info["model_config"]["max_model_len"] == cfg["length"] <= self.capacity
                and scheduler["max_num_seqs"] == (1 if ordinary else 4)
                and scheduler["max_num_batched_tokens"] == (4096 if self.long else 512)
                and info["parallel_config"]["world_size"] == 1
                and cache["enable_prefix_caching"] is self.long, "Incorrect worker settings")
        if self.long:
            if cfg.get("diagnostic_only"):
                from scripts.mini_headroom import capacity_check
                capacity_check(self.capacity, scheduler["async_scheduling_depth"])
                require(scheduler["async_scheduling"] is True, "Expected asynchronous scheduling")
            require(cache["prefix_cache_retention_interval"] == 16384 and
                    serve.mini_cache_alignment(cache) == (32 if cfg["target"] == "bf16" else 64),
                    "Different long-cache layout")
        if ordinary:
            check_worker(worker, "control" if cfg["target"] == "bf16" else "int8",
                         cfg["site_sha256"], self.formats)
        if diagnostic:
            from scripts.mini_diagnostic import check_bindings
            require(not self.long and not info.get("speculative_config"), "Unexpected diagnostic runtime")
            (out/"inspect-bindings").touch(exist_ok=False)
            serve.greedy_batch([[130]*32], max_tokens=1)
            check_bindings(read(out/"bindings.json"), cfg["target"])
        if not ordinary:
            self.phase("recovery")
            recovery(out, self.long)
            dspark_observe.wait_for_returns(out, "recovery", native_size=1)
            self.phase("warmup-1")
        mark = self.offset()
        fixed = self.inputs["fixed"]["conflict/first"]
        prompt = fixed["ids"][:fixed["start"]]
        row, = serve.greedy_batch([prompt], max_tokens=16)
        known = row["token_ids"][0] == fixed["ids"][fixed["start"]]
        require(known or diagnostic, "Failed known answer")
        if ordinary:
            require(serve.graph_counts(self.graph_log(mark)).get("1", 0) >= 15, "Ordinary graph fallback")
        else:
            dspark_observe.wait_for_returns(out, "warmup-1", native_size=1)
            self.check_dispatch(out, cfg)
        if diagnostic:
            save(out/"probe.json", dict(known_answer=known, timing_eligible=False, row=row))
            return row
        save(out/"admission.json", dict(capacity=self.capacity, known_answer=known,
                                        recovery=not ordinary, site=cfg["site_sha256"]))

    def check_dispatch(self, out, cfg):
        bench.check(out, cfg, self.formats)

    def scores(self):
        scores = {}
        for key, item in self.inputs["fixed"].items():
            ids = item["ids"]
            (values, top), = serve.teacher([ids], details=True)
            scores[key] = dict(start=item["start"], prompt=digest(ids), scores=values,
                               top=[token[0][0] for token in top])
        return scores

    def offset(self):
        spec_bench.drain_graph_stats()
        return self.log.stat().st_size

    def graph_log(self, offset):
        spec_bench.drain_graph_stats()
        with self.log.open("rb") as f:
            f.seek(offset)
            return f.read().decode(errors="replace")

    def snapshot(self, name):
        return spec_bench.scrape(self.directory, name, True)

    def peak(self):
        devices = telemetry.summarize(rows(self.directory/"hbm.jsonl"))
        require(len(devices) == 1 and devices[0]["samples"] > 1, "Missing single-device telemetry")
        return devices[0]["sampled_peak_bytes"]

    def retrieve(self):
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file("/model/tokenizer.json")
        result = []
        for label in ("amber", "cobalt", "jade", "amber"):
            phase = f"measured-{self.index}"
            self.index += 1
            self.phase(phase)
            ids = self.inputs["history"] + self.inputs["needles"][label]
            body = dict(dspark_device.request(ids, 256), logprobs=1, stream=True,
                        stream_options={"include_usage": True})
            req = urllib.request.Request(serve.ADDRESS+"/v1/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            scores = []
            def events(response):
                for line in response:
                    if line.startswith(b"data:") and line[5:].strip() != b"[DONE]":
                        for choice in json.loads(line[5:]).get("choices", []):
                            if choice.get("logprobs"):
                                scores.extend(choice["logprobs"]["token_logprobs"])
                    yield line
            start = time.perf_counter()
            with urllib.request.urlopen(req, timeout=6600 if not result else 300) as response:
                r = dspark_device.parse(events(response), start, report_cache=True)
            dspark_observe.wait_for_returns(self.directory, phase, native_size=1)
            require(r["prompt_token_ids"] == ids and r["prompt_tokens"] == len(ids)
                    and r["completion_tokens"] == len(r["output_token_ids"]) == len(scores)
                    and all(type(s) in (float, int) and math.isfinite(s) for s in scores),
                    "Changed retrieval prompt or missing scores")
            if self.settings.get("diagnostic_only"):
                start_id = read(self.directory/dspark_observe.MARKER)["start_id"]
                bench.verify_streams(self.directory, start_id, phase, [dict(input_ids=ids)], [r], 7,
                                     hits=r["cached_tokens"], headroom=True)
            visible, _ = answer(tokenizer, dict(token_ids=r["output_token_ids"], finish_reason=r["finish"]))
            result.append(dict(label=label, passed=visible == NEEDLES[label], scores=scores,
                               hits=r["cached_tokens"], tokens=r["completion_tokens"],
                               ttft=r["first"]-start, output=digest(r["output_token_ids"])))
        return result


def supervised(inputs, out, *, end, manifest, diagnostic=None):
    """Called only by a fresh external rental supervisor inside the verified, offline image."""
    from scripts.mini_study import RESERVE, Study
    from scripts.mini_study_package import verified_plan
    require(os.name == "posix" and os.environ.get("ROCR_VISIBLE_DEVICES") == "0" and
            math.isfinite(end) and end-time.time() > RESERVE, "Wrong device or expired allowance")
    plan = verified_plan(manifest)
    check_version()
    model = Path("/model")
    require(not checkpoint_check(model, hash_weights=True), "Changed Mini checkpoint")
    require(dspark.verify_draft(Path("/mtp")) == plan["draft"], "Changed draft")
    driver = Device(read(inputs), plan["servers"])
    driver.formats = expert_formats(read(model/"hf_quant_config.json"), 24)
    if diagnostic is not None:
        if diagnostic == "long-headroom":
            from scripts.mini_headroom import run
            require(not plan["mixed"], "Expected BF16-only release")
            return run(driver, out, end)
        from scripts.mini_diagnostic import diagnose, boundary
        require(diagnostic in ("accuracy", "boundary", "headroom"), "Unknown diagnostic")
        if diagnostic == "accuracy":
            return diagnose(driver, out, end)
        return boundary(driver, out, end, headroom=diagnostic == "headroom")
    study = Study(driver, out, mixed=plan["mixed"], end=end)
    study.data.update(manifest_sha256=manifest, plan_sha256=digest(plan))
    return study.run()
