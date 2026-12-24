"""Target-only serving checks inside the disconnected qualification container."""

import json
import os
import re
import subprocess
import time
from http.client import HTTPConnection

from vllm_cdna2.io import digest, read, save
from vllm_cdna2.models.mistral5_nano.nano_full import CASES, require
from vllm_cdna2.models.mistral5_nano.qualification import boundaries, worker_inputs

PORT = 18081


def post(path, *, expected_status=200, timeout=120, **fields):
    client = HTTPConnection("127.0.0.1", PORT, timeout=timeout)
    try:
        body = dict(model="nano-4k", temperature=0, return_token_ids=True, **fields)
        client.request("POST", "/v1/" + path, json.dumps(body), {"Content-Type": "application/json"})
        response = client.getresponse()
        data = json.loads(response.read())
        require(response.status == expected_status, f"HTTP {response.status}: {str(data)[:512]}")
        return data
    finally:
        client.close()


def length_rejection(reason):
    return isinstance(reason, str) and bool(
        re.search(r"\bmaximum (?:model |context )?length (?:is|of) 4096\b", reason, re.I)
    )


def completions(baseline):
    names = ("english", "code")
    result = post("completions", prompt=[CASES[n][0] for n in names], max_tokens=8)
    choices = sorted(result["choices"], key=lambda c: c["index"])
    for i, (choice, name) in enumerate(zip(choices, names, strict=True)):
        require(
            choice["index"] == i
            and choice["prompt_token_ids"] == CASES[name][1]
            and choice["token_ids"] == baseline[name]["tokens"]
            and choice["finish_reason"] == baseline[name]["finish"]
            and choice["text"].strip(),
            "HTTP completion mismatch: " + name,
        )
    return choices


def exercise(baseline, chat, boundary):
    choices = completions(baseline)
    response = post("chat/completions", messages=[{"role": "user", "content": "What is 2+2?"}], max_tokens=32)
    (choice,) = response["choices"]
    require(
        digest(response["prompt_token_ids"]) == chat["template"]
        and choice["token_ids"] == chat["tokens"]
        and choice["finish_reason"] == chat["finish"]
        and choice["message"]["content"] == chat["text"],
        "HTTP chat differs from direct target",
    )
    prompt = boundaries()
    started = time.perf_counter()
    response = post(
        "completions", prompt=prompt, max_tokens=8, ignore_eos=True, add_special_tokens=False, timeout=600
    )
    elapsed = time.perf_counter() - started
    (long,) = response["choices"]
    require(
        long["prompt_token_ids"] == prompt
        and long["token_ids"] == boundary["tokens"]
        and long["finish_reason"] == boundary["finish"] == "length"
        and response["usage"]["total_tokens"] == 4096,
        "HTTP 4K mismatch",
    )
    rejected = post(
        "completions", prompt=prompt + [1] * 9, max_tokens=1, add_special_tokens=False, expected_status=400
    )
    reason = rejected.get("error", rejected).get("message", "")
    require(length_rejection(reason), "Unexpected over-limit rejection")
    # Reuse the same server after the 400. A healthy process can still serve stale slots.
    completions(baseline)
    return dict(
        completions=choices,
        chat=choice,
        boundary=long["token_ids"],
        seconds_4k=elapsed,
        over_limit=reason,
        recovered=True,
    )


def smoke(
    model,
    kit,
    root,
    identity,
    *,
    control="target-1",
    qualification_slots=None,
    output_name="http",
    **metadata,
):
    baseline, _ = worker_inputs(kit, model, identity)
    chat = read(root / control / "result.json")["chat"]
    cmd = [
        "vllm",
        "serve",
        str(model),
        "--config",
        str(kit / "nano-4k.yaml"),
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT),
        "--served-model-name",
        "nano-4k",
    ]
    if qualification_slots is not None:
        require(qualification_slots in (2, 4), "Bad HTTP capacity")
        cmd.extend(["--max-num-seqs", str(qualification_slots)])
    server = subprocess.Popen(cmd, env={**os.environ, "VLLM_ENABLE_V1_MULTIPROCESSING": "1"})
    try:
        deadline = time.monotonic() + 900
        while True:
            if qualification_slots and time.monotonic() > deadline:
                raise TimeoutError("C4 readiness timeout")
            if server.poll() is not None:
                raise RuntimeError("vLLM server exited before readiness")
            client = HTTPConnection("127.0.0.1", PORT, timeout=3)
            try:
                client.request("GET", "/health")
                if client.getresponse().status == 200:
                    break
            except OSError:
                pass
            finally:
                client.close()
            time.sleep(2)
        results = exercise(baseline, chat, read(root / control / "boundary.json"))
        if qualification_slots:
            names = ("english", "code", "french", "maths")[:qualification_slots]
            response = post("completions", prompt=[CASES[n][0] for n in names], max_tokens=8)
            for i, (choice, name) in enumerate(
                zip(sorted(response["choices"], key=lambda c: c["index"]), names, strict=True)
            ):
                require(
                    choice["index"] == i
                    and choice["prompt_token_ids"] == CASES[name][1]
                    and choice["token_ids"] == baseline[name]["tokens"]
                    and choice["finish_reason"] == baseline[name]["finish"],
                    "HTTP recovery drift",
                )
            results["recovery"] = True
        if server.poll() is not None:
            raise RuntimeError("Server exited during loopback checks")
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=10)
    save(
        root / output_name / "result.json",
        dict(stage="complete", identity=digest(identity), **metadata, **results),
    )
