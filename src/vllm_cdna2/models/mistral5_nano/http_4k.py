"""Optional stock vLLM loopback smoke, inside the disconnected qualification container."""

import json
import os
import subprocess
import time
from http.client import HTTPConnection

from vllm_cdna2.io import read, save
from vllm_cdna2.models.mistral5_nano.nano_full import CASES, require
from vllm_cdna2.models.mistral5_nano.qualification import inputs

PORT = 18081


def post(path, **fields):
    client = HTTPConnection("127.0.0.1", PORT, timeout=120)
    try:
        body = dict(model="nano-4k", temperature=0, return_token_ids=True, **fields)
        client.request("POST", "/v1/" + path, json.dumps(body), {"Content-Type": "application/json"})
        response = client.getresponse()
        data = json.loads(response.read())
        require(response.status == 200, f"HTTP {response.status}: {data}")
        return data
    finally:
        client.close()


def exercise(baseline, chat):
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
    response = post("chat/completions", messages=[{"role": "user", "content": "What is 2+2?"}], max_tokens=32)
    (choice,) = response["choices"]
    require(
        choice["token_ids"] == chat["tokens"] and choice["finish_reason"] == chat["finish"],
        "HTTP chat differs from direct target",
    )
    return dict(completions=choices, chat=choice)


def smoke(model, kit, root, identity):
    baseline, _, now = inputs(kit, model, verify=False)
    require(identity == now, "Changed HTTP inputs")
    chat = read(root / "target-1" / "result.json")["chat"]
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
    server = subprocess.Popen(cmd, env={**os.environ, "VLLM_ENABLE_V1_MULTIPROCESSING": "1"})
    try:
        while True:
            require(server.poll() is None, "vLLM server exited before readiness")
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
        results = exercise(baseline, chat)
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=10)
    save(root / "http" / "result.json", dict(stage="complete", **results))
