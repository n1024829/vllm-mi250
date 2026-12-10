"""Loopback Mini probes used inside the pinned container."""
import concurrent.futures
import json
import math
import os
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

from .io import read, save, save_rows
from .models import DATA, MINI, models
from .precision import expert_formats

ADDRESS = "http://127.0.0.1:18080"
MODEL = "mini-campaign"


def call(path, data=None, timeout=120):
    request = urllib.request.Request(ADDRESS + path,
                                     json.dumps(data).encode() if data is not None else None,
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as stream:
        payload = stream.read()
        return json.loads(payload) if payload else None


def prompt_tokens(text):
    ids = call("/tokenize", {"model": MODEL, "prompt": text})["tokens"]
    if not ids or any(type(token) is not int for token in ids):
        raise ValueError("Tokenization returned no token IDs")
    return ids


def stream_request(tokens, length, case_id):
    data = {"model": MODEL, "prompt": tokens, "max_tokens": length,
            "temperature": 0, "seed": 7, "ignore_eos": True, "stream": True,
            "stream_options": {"include_usage": True}, "return_token_ids": True}
    request = urllib.request.Request(ADDRESS + "/v1/completions", json.dumps(data).encode(),
                                     {"Content-Type": "application/json"})
    start = time.perf_counter()
    first = last = None
    observed = []
    usage = None
    with urllib.request.urlopen(request, timeout=150) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            chunk = json.loads(payload)
            if chunk.get("error"):
                raise ValueError(str(chunk["error"]))
            for choice in chunk.get("choices", []):
                ids = choice.get("token_ids") or []
                if ids:
                    last = time.perf_counter()
                    first = last if first is None else first
                    observed.extend(ids)
            if chunk.get("usage"):
                usage = chunk["usage"]
    end = time.perf_counter()
    trusted_count = usage and usage.get("completion_tokens") == len(observed)
    return {"prompt_id": case_id, "start": start, "end": end, "input_tokens": len(tokens),
            "output_tokens": len(observed), "output_token_ids": observed, "prompt_token_ids": tokens,
            "status": "pass" if trusted_count and len(observed) == length else "failed",
            "error": None if trusted_count and len(observed) == length else "length or token accounting mismatch",
            "ttft_s": first - start if first is not None else None,
            "tpot_s": (last - first) / (len(observed) - 1) if len(observed) > 1 else None}


def forced_logprobs(value):
    """Read target-token scores from vLLM's prompt Logprob mapping."""
    scores = []
    for token, entries in zip(value["prompt_token_ids"], value["prompt_logprobs"], strict=True):
        if entries is not None:
            entry = entries[str(token)]
            score = float(entry["logprob"])
            if not math.isfinite(score):
                raise ValueError("Server returned a non-finite target logprob")
            scores.append(score)
    if not scores:
        raise ValueError("Server returned no target logprobs")
    return scores


def teacher(prompts):
    result = call("/v1/completions", {"model": MODEL, "prompt": prompts, "max_tokens": 1,
                                     "temperature": 0, "seed": 7, "logprobs": 1,
                                     "prompt_logprobs": 8, "return_token_ids": True,
                                     "return_tokens_as_token_ids": True})
    choices = sorted(result["choices"], key=lambda choice: choice["index"])
    return [forced_logprobs(choice) for choice in choices]


def compare_oracle(path, revision):
    data = read(path)
    if data.get("revision") != revision or not data.get("implementation") or not data.get("cases"):
        raise ValueError("Reference must identify its independent runtime and the pinned checkpoint")
    out = []
    for case in data["cases"]:
        refs = case["target_logprobs"]
        ids = case["token_ids"]
        if len(refs) != len(ids) - 1 or not refs or not all(math.isfinite(value) for value in refs):
            raise ValueError("Reference scores must cover every target token")
        actual = teacher([ids])[0]
        delta = [a - r for a, r in zip(actual, refs, strict=True)]
        max_diff = max(abs(x) for x in delta)
        nll = -sum(actual) / len(actual)
        nll_delta = -sum(delta) / len(actual)
        out.append({"stage": "independent_teacher_forcing", "case": case["id"],
                    "reference_id": data["implementation"], "target_tokens": len(actual),
                    "expected": refs, "observed": actual, "mean_nll_delta": nll_delta,
                    "perplexity": math.exp(nll) if nll < 700 else None, "max_difference": max_diff,
                    "verdict": "pass" if max_diff <= 0.10 and nll_delta <= 0.01 else "failed"})
    return out


def isolation(groups=None):
    if groups is None:
        groups = [65, 511, 513, 1023, 1025, 2047, 2049]
    alpha = prompt_tokens(" The patient heron waited by the river.")
    beta = prompt_tokens(" A copper train climbed a snowy mountain.")
    records = []
    for length in groups:
        a = (alpha * length)[:length]
        b = (beta * length)[:length]
        alone = [teacher([a])[0], teacher([b])[0]]
        self_a, self_b = teacher([a, a]), teacher([b, b])
        ab, ba = teacher([a, b]), teacher([b, a])
        for case, ref, output in (
                ("A-alone-to-AA", alone[0], self_a[0]), ("B-alone-to-BB", alone[1], self_b[0]),
                ("A-slot0", self_a[0], ab[0]), ("A-slot1", self_a[1], ba[1]),
                ("B-slot0", self_b[0], ba[0]), ("B-slot1", self_b[1], ab[1])):
            differences = [abs(x - y) for x, y in zip(ref, output, strict=True)]
            maximum = max(differences)
            records.append({"stage": "isolation", "case": f"{length}-{case}",
                            "reference_id": "same-runtime-teacher-forced",
                            "position": differences.index(maximum) + 1,
                            "expected": ref, "observed": output, "tolerance": 0.10,
                            "verdict": "pass" if maximum < 0.10 else "failed"})
    return records


def application():
    records = []
    for group, cases in read(DATA / "prompts.json").items():
        if not isinstance(cases, list):
            continue
        for index, case in enumerate(cases):
            question = {"model": MODEL, "messages": [{"role": "user", "content": case["prompt"]}],
                        "temperature": 0, "seed": 7, "reasoning_effort": "low", "max_tokens": 128}
            result = call("/v1/chat/completions", question)
            text = result["choices"][0]["message"].get("content") or ""
            if "json" in case:
                try:
                    ok = json.loads(text.strip()) == case["json"]
                except ValueError:
                    ok = False
            else:
                ok = case["contains"] in text
            records.append({"stage": "application", "case": f"{group}-{index}",
                            "observed": text, "expected": case, "verdict": "pass" if ok else "failed"})
    return records


def serve_command(trial):
    command = ["vllm", "serve", "/model", "--served-model-name", MODEL,
               "--host", "127.0.0.1", "--port", "18080", "--tokenizer-mode", "inkling",
               "--reasoning-parser", "inkling", "--tool-call-parser", "inkling",
               "--tensor-parallel-size", str(trial.get("tp", 1)), "--distributed-executor-backend", "mp",
               "--dtype", "bfloat16", "--no-enable-prefix-caching", "--max-model-len", "4096",
               "--max-num-batched-tokens", "512", "--max-num-seqs", "16",
               "--disable-custom-all-reduce", "--disable-extensible-kv-cache", "--limit-mm-per-prompt", '{"image":0}']
    if trial.get("mode", "eager") == "eager":
        command.append("--enforce-eager")
    else:
        command.extend(["--compilation-config", '{"cudagraph_capture_sizes":[1,2,4,8,16]}'])
    if trial["runtime"] == "plugin":
        command.extend(["--model-impl", "vllm"])
    return command


def worker_evidence(trial, output, formats, version):
    workers = []
    for rank in range(trial["tp"]):
        record = read(output / f"worker-{rank}.json")
        if (record["vllm"] != version or record["rank"] != rank
                or record["model"] != "cdna2.mini" or record["experts"] != "cdna2_inkling.moe"
                or record["loop_passes"] != trial["shape"]["loop_passes"]
                or tuple(record["formats"]) != formats):
            raise ValueError(f"Unexpected Mini backend or precision on worker {rank}")
        workers.append(record)
    return workers


def mini(trial, output, profile=False):
    command = serve_command(trial)
    env = dict(os.environ, VLLM_USE_RUST_FRONTEND="0")
    if trial["runtime"] == "plugin":
        env["CDNA2_EVIDENCE_DIR"] = str(output.resolve())
    if profile:
        command = ["rocprofv3", "--kernel-trace", "--hip-trace", "--output-directory",
                   str(output / "traces"), "--"] + command
    save(output / "server-command.json", command)
    with (output / "logs/server.log").open("w", encoding="utf-8") as logs:
        process = subprocess.Popen(command, env=env, stdout=logs, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        requests = []
        accuracy = []
        try:
            start = time.monotonic()
            while True:
                if process.poll() is not None:
                    raise RuntimeError("Mini exited during startup. See server.log")
                try:
                    call("/health", timeout=2)
                except (OSError, ValueError):
                    if time.monotonic() - start > 480:
                        raise TimeoutError("Mini startup deadline")
                    time.sleep(2)
                else:
                    break
            save(output / "startup.json", {"seconds": time.monotonic() - start})
            workers = []
            if trial["runtime"] == "plugin":
                from .runtime import check_version
                layers = models()[MINI]["config"]["text_config"]["num_hidden_layers"]
                formats = expert_formats(read("/model/hf_quant_config.json"), layers)
                workers = worker_evidence(trial, output, formats, check_version())
            long = prompt_tokens(" Benchmark prompt using integers, names, and repeated words.")
            if profile:
                stream_request((long * 128)[:256], 16, "trace")
                return {"verdict": "diagnostic", "trace": "rocprofv3"}
            with (output / "logs/server.log").open(encoding="utf-8", errors="replace") as server_log:
                save(output / "dispatch.json", {"mode_requested": trial["mode"], "workers": workers,
                     "backend_log_lines": [line.strip() for line in server_log
                                           if any(key in line.lower() for key in ("backend", "graph", "aiter", "triton"))][-60:],
                     "graph_replay_verified": False if trial["mode"] == "graph" else None})
            for index in range(3):
                stream_request((long * 1024)[:1024], 32, f"warmup-{index}")
            # The stock image does not contain the legacy T3 script.
            for _ in range(3):
                accuracy.extend(isolation([65]))
                save_rows(output / "accuracy.jsonl", accuracy)
                if any(row["verdict"] == "failed" for row in accuracy):
                    break
            if not any(row["verdict"] == "failed" for row in accuracy):
                if trial["runtime"] == "plugin":
                    accuracy.extend(isolation([511, 513, 1023, 1025, 2047, 2049]))
                    save_rows(output / "accuracy.jsonl", accuracy)
                accuracy.extend(application())
                if Path("/oracle.json").is_file():
                    accuracy.extend(compare_oracle("/oracle.json", trial["revision"]))
                save_rows(output / "accuracy.jsonl", accuracy)
            cells = [(trial["input_tokens"], trial["concurrency"], trial["blocks"])]
            if all(row["verdict"] == "pass" for row in accuracy):
                cells += [(1024, n, 3) for n in (2, 4, 8, 16)]
                cells += [(n, c, 3) for n in (128, 3840) for c in (1, 4)]
            for length, concurrency, repeats in cells:
                for block in range(repeats):
                    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
                        futures = [pool.submit(stream_request, (long * length)[:length],
                                               trial["output_tokens"], f"{length}-{block}-{i}")
                                   for i in range(concurrency)]
                        for job in futures:
                            row = job.result()
                            row.update(block=block, concurrency=concurrency)
                            requests.append(row)
                    save_rows(output / "requests.jsonl", requests)
            return {
                "verdict": "failed" if any(row["verdict"] == "failed" for row in accuracy + [
                    {"verdict": item["status"]} for item in requests]) else "provisional",
                "coverage": ("runtime and supplied teacher-forced fixtures" if Path("/oracle.json").is_file()
                             else "runtime regression, without independent model scores"),
                "isolation_failed": any(row["stage"] == "isolation" and row["verdict"] == "failed"
                                        for row in accuracy),
            }
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
