"""Check one MI250 replica on MI210 with two private histories and three warm follow-ups."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import time
from threading import Barrier
import urllib.request

from cdna2 import serve, spec_bench, telemetry
from cdna2.io import digest, read, rows, save
from cdna2.mini_frames import END
from cdna2.mini_kv_dspark import CHAT_SLOTS, SHARED_WINDOW
from cdna2.runtime import check_version
from scripts import dspark_device, mini_reader_gate
from scripts.dspark_pair import require
from scripts.mi210.long_cache import answer

HISTORY = 262144
CODES = ("Q7X9", "R3N8")
TASKS = ("deduplicating lines while preserving order", "merging two sorted lists")


def fixtures(encode, render):
    """Use the native renderer. Vary the first page and insert each code at a different depth."""
    def frame(messages):
        return render(messages, encode, reasoning_effort=.2)

    cases = []
    for lane, (code, note, position) in enumerate(zip(
            CODES, (" blue pebble", " yellow leaf"), (128, HISTORY//2), strict=True)):
        start = dict(role="user", content=f"Project {lane+1}. Remember its access code. Ignore the notes.\n")
        first = frame([start])
        require(first[-1] == END, "Unexpected native Mini framing")
        prompt = first[:-1]
        pad = encode.encode_text(note)
        question = encode.encode_text("\nWhat was this project's access code? Reply with only that code.") + [END]

        def fill(end):
            n = end - len(prompt)
            require(n >= 0 and pad, "Invalid private history")
            prompt.extend((pad * (n//len(pad) + 1))[:n])

        fill(position)
        prompt.extend(encode.encode_text(f"\nThe access code is {code}.\n"))
        fill(HISTORY-len(question))
        prompt.extend(question)

        def follow(task):
            messages = [start, dict(role="assistant", content=code),
                        dict(role="user", content=f"Write a Python function for {task}. Include three unit tests "
                             "and explain the edge cases. Keep the answer under 300 words.")]
            full = frame(messages)
            require(full[:len(first)] == first, "Renderer changed the previous turn")
            return full[len(first):]

        cases.append(dict(prompt=prompt, burst=follow(TASKS[lane])))
        if lane == 0:
            cases[0]["solo"] = follow("validating IPv4 addresses")
    validate(cases)
    return cases


def validate(cases):
    require(len(cases) == CHAT_SLOTS and len({tuple(c["prompt"][:32]) for c in cases}) == CHAT_SLOTS,
            "Expected two independent first pages")
    for lane, case in enumerate(cases):
        expected = {"prompt", "burst", "solo"} if lane == 0 else {"prompt", "burst"}
        require(set(case) == expected, "Missing follow-up")
        require(len(case["prompt"]) == HISTORY and all(
            ids and ids[-1] == END and all(type(t) is int and 0 <= t < 200058 for t in ids)
            for ids in case.values()), "Invalid Mini token IDs or lengths")
        for name in case.keys() - {"prompt"}:
            require(HISTORY + len(case[name]) + 512 + 16 <= SHARED_WINDOW, "Insufficient verification headroom")


def query(case, lane, phase, barrier):
    cold = phase == "cold"
    ids = case["prompt"] if cold else case["prompt"] + case[phase]
    cap = 256 if cold else 512
    body = dspark_device.request(ids, cap)
    body.update(temperature=1.0, top_p=1.0, top_k=-1, seed=7+lane, stream=True,
                stream_options={"include_usage": True})
    req = urllib.request.Request(serve.ADDRESS+"/v1/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    barrier.wait(timeout=30)
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=3600 if cold else 120) as response:
        row = dspark_device.parse(response, start, report_cache=True)
    n = row["completion_tokens"]
    require(row["prompt_token_ids"] == ids and row["prompt_tokens"] == len(ids)
            and 0 < n == len(row["output_token_ids"]) <= cap
            and all(type(t) is int and 0 <= t < 200058 for t in row["output_token_ids"])
            and (row["finish"] == "stop" or (row["finish"] == "length" and n == cap)),
            "Prompt, completion or stop mismatch")
    return row


def counters():
    with urllib.request.urlopen(serve.ADDRESS+"/metrics", timeout=15) as response:
        text = response.read().decode()
    value, = [float(line.split()[-1]) for line in text.splitlines()
              if line.startswith("vllm:num_preemptions_total{")]
    return dict(spec_bench.metrics(text, True), preemptions=value)


def record(row):
    duration = row["last"] - row["first"]
    return dict(cached=row["cached_tokens"], prompt=row["prompt_tokens"], tokens=row["completion_tokens"],
                finish=row["finish"], ttft_s=row["first"]-row["start"], seconds=row["end"]-row["start"],
                decode_tps=(row["completion_tokens"]-1)/duration if duration > 0 else None)


def run(cases, tokenizer, out):
    validate(cases)
    model, = serve.call("/v1/models")["data"]
    require(model["id"] == serve.MODEL and model["max_model_len"] == SHARED_WINDOW, "Unexpected server")
    result = dict(inputs=digest(cases), chats_per_replica=CHAT_SLOTS, replicas_tested=1, cold=[], passed=False)
    path = out / "report.json"
    for lane, case in enumerate(cases):
        row = query(case, lane, "cold", Barrier(1))
        visible, _ = answer(tokenizer, dict(token_ids=row["output_token_ids"], finish_reason=row["finish"]))
        result["cold"].append(dict(record(row), correct=visible == CODES[lane]))
        save(path, result)
        print("Filled private history", lane+1, result["cold"][-1], flush=True)
    before = counters()
    for phase, group in (("solo", cases[:1]), ("burst", cases)):
        barrier = Barrier(len(group))
        with ThreadPoolExecutor(max_workers=len(group)) as pool:
            tasks = [pool.submit(query, case, lane, phase, barrier) for lane, case in enumerate(group)]
            streams = [t.result() for t in tasks]
        records = [record(r) for r in streams]
        rates = [r["decode_tps"] for r in records if r["decode_tps"] is not None]
        elapsed = max(r["end"] for r in streams) - min(r["start"] for r in streams)
        overlap = min(r["last"] for r in streams) - max(r["first"] for r in streams)
        result[phase] = dict(requests=records, median_tps=median(rates) if rates else None,
                             slowest_tps=min(rates, default=None), median_ttft_s=median(r["ttft_s"] for r in records),
                             overlap_s=max(0, overlap), aggregate_tps=sum(r["tokens"] for r in records)/elapsed)
        save(path, result)
        print(phase, result[phase], flush=True)
    after = counters()
    result["warm_counters"] = spec_bench.delta(before, after, 1 + len(cases), True)
    result["preemptions"] = after["preemptions"]
    result["passed"] = (all(r["correct"] and r["cached"] == 0 for r in result["cold"])
                        and after["preemptions"] == before["preemptions"] == 0
                        and result["burst"]["overlap_s"] > 0
                        and all(r["cached"] >= HISTORY and r["decode_tps"] is not None
                                for phase in ("solo", "burst") for r in result[phase]["requests"]))
    return result


def startup(log):
    require("Mini DSpark loaded with probabilistic drafting" in log
            and f"logits shape [{CHAT_SLOTS}, 7, 200058], packed verifier True" in log, "Missing packed sampler identity")
    match = re.search(r"GPU KV cache size: ([\d,]+) tokens", log)
    return int(match[1].replace(",", "")) if match else None


def worker_logging(out):
    """Keep the worker's sampler and cache evidence visible in this server's log."""
    path = out/"worker-logging.json"
    # Stock vLLM configures its own namespace only. cdna2 is a sibling logger.
    stream = dict(handlers=["stdout"], level="INFO", propagate=False)
    save(path, dict(version=1, disable_existing_loggers=False,
                    formatters={"worker": {"format": "%(asctime)s %(process)d %(levelname)s %(name)s %(message)s"}},
                    handlers={"stdout": {"class": "logging.StreamHandler", "stream": "ext://sys.stdout",
                                         "formatter": "worker"}},
                    loggers={"vllm": stream, "cdna2.dspark_worker": stream}))
    return str(path)


def live(job, out):
    """Run only in the isolated job container. Leave partial evidence on failure."""
    from tokenizers import Tokenizer
    check_version()
    cases = read(job/"cases.json")
    validate(cases)
    tokenizer = Tokenizer.from_file("/model/tokenizer.json")
    build = read(job/"build.json")
    decision = mini_reader_gate.select(job, out, build)
    selected = decision["selected"]
    site = job/mini_reader_gate.SITES[selected]
    log = out/"server.log"
    cmd = ["vllm", "serve", "/model", "--config", str(job/"profile.yaml"),
           "--port", "18080", "--served-model-name", serve.MODEL]
    with log.open("x") as stream, spec_bench.memory(out):
        server = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT, cwd="/tmp",
                                  env=dict(os.environ, PYTHONPATH=str(site),
                                           VLLM_LOGGING_CONFIG_PATH=worker_logging(out)))
        try:
            for _ in range(900):
                require(server.poll() is None, "Mini exited during startup")
                try:
                    serve.call("/v1/models", timeout=2)
                    break
                except OSError:
                    time.sleep(2)
            else:
                raise TimeoutError("Mini startup timeout")
            capacity = startup(log.read_text(errors="replace"))
            result = run(cases, tokenizer, out)
            result["packaged_build"] = build
            result["reader"] = decision
            result["active_site"] = build.get("reader_sites", {"original": build["site"]})[selected]
            result["reported_cache_tokens"] = capacity
            evidence = log.read_text(errors="replace")
            result["cache_bindings_verified"] = "Mini DSpark verified BF16 cache bindings" in evidence
            widths = sorted(set(map(int, re.findall(r"Mini q8local width=(\d+)", evidence))))
            result["q8local_widths"] = widths
            result["passed"] &= result["cache_bindings_verified"] and widths == ([1, 2] if selected == "q8local" else [])
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
    result["hbm_devices"] = telemetry.summarize(rows(out/"hbm.jsonl"))
    save(out/"report.json", result)
    require(result["passed"], "Mini final check failed, inspect report.json and server.log")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--live", action="store_true", required=True, help="Start the one local MI210 job")
    cli.parse_args()
    live(Path("/job"), Path("/results"))
