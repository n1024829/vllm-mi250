"""Check an idle loopback vLLM server running the Mini probabilistic profile."""
import argparse
import json
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from cdna2 import spec_bench
from scripts.dspark_device import parse
from scripts.dspark_pair import require


def check(port=8000, rounds=1):
    base = f"http://127.0.0.1:{port}"

    def fetch(path, **body):
        data = json.dumps(body).encode() if body else None
        request = urllib.request.Request(base + path, data, {"Content-Type": "application/json"})
        return urllib.request.urlopen(request, timeout=120)

    def api(path, **body):
        with fetch(path, **body) as stream:
            return json.load(stream)

    def metrics():
        with fetch("/metrics") as stream:
            text = stream.read().decode()
        counters = spec_bench.metrics(text, True)
        for line in text.splitlines():
            if line.startswith("vllm:spec_decode_num_verified_tokens_per_pos_total{"):
                match = re.fullmatch(r'.*\{[^}]*\bposition="([0-6])"[^}]*\}\s+(\S+)', line)
                require(match is not None, "Unexpected verification position")
                key, value = "verified_pos" + match[1], float(match[2])
                require(key not in counters and value.is_integer() and value >= 0, "Invalid verification counter")
                counters[key] = int(value)
        preemptions, = [float(line.split()[-1]) for line in text.splitlines()
                        if line.startswith("vllm:num_preemptions_total{")]
        counters["preemptions"] = preemptions
        return counters

    model, = api("/v1/models")["data"]
    name = model["id"]
    route = "/v1/completions"
    try:
        with fetch(route, model=name, prompt="probe", max_tokens=1, temperature=0):
            raise ValueError("Missing probabilistic request validation")
    except urllib.error.HTTPError as error:
        with error:
            require(error.code == 400 and b"Mini probabilistic DSpark requires temperature" in error.read(),
                    "Unexpected request validation error")

    # Warm up the chat parser and require a natural stop on a known answer.
    chat = api("/v1/chat/completions", model=name, max_tokens=512, seed=317, reasoning_effort="low",
               messages=[dict(role="user", content="What is 12 times 7? Reply with the number only.")])
    choice, = chat["choices"]
    require(choice["finish_reason"] == "stop" and (choice["message"]["content"] or "").strip() == "84"
            and 0 < chat["usage"]["completion_tokens"] <= 512, "Mini known-answer or natural-stop failure")
    common = dict(model=name, stream=True, stream_options={"include_usage": True},
                  ignore_eos=True, add_special_tokens=False, return_token_ids=True, skip_special_tokens=False)

    def fixed(index):
        prompt = [130 + index % 4] * 32
        cap = 32 * (1 + index % 4)
        ready.wait()
        start = time.perf_counter()
        with fetch(route, **common, prompt=prompt, max_tokens=cap, seed=1937+index) as response:
            row = parse(response, start)
        require(row["prompt_token_ids"] == prompt and row["prompt_tokens"] == len(prompt)
                and row["finish"] == "length" and row["completion_tokens"] == len(row["output_token_ids"]) == cap
                and all(type(t) is int and 0 <= t < 200058 for t in row["output_token_ids"]),
                "Invalid fixed stream, slot association or token accounting")
        return row["first"], row["last"]

    # Close a live response, then fill every slot and exercise shrinking batches.
    with fetch(route, **common, prompt=[129]*32, max_tokens=512, seed=750) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            require(line[5:].strip() != b"[DONE]", "No live stream to cancel")
            choices = json.loads(line[5:]).get("choices", [])
            if choices and choices[0].get("token_ids") and not choices[0].get("finish_reason"):
                break
        else:
            raise ValueError("No live stream to cancel")
    # Wait until cancellation has drained, so it cannot inflate the measurement.
    for _ in range(100):
        with fetch("/metrics") as stream:
            text = stream.read().decode()
        if all([float(line.split()[-1]) for line in text.splitlines()
                if line.startswith(f"vllm:num_requests_{state}{{")] == [0] for state in ("running", "waiting")):
            break
        time.sleep(.1)
    else:
        raise ValueError("Server did not become idle after disconnect")
    before = metrics()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i in range(rounds):
            ready = Barrier(4, timeout=10)
            spans = list(pool.map(fixed, range(4*i, 4*i+4)))
            require(max(first for first, _ in spans) < min(last for _, last in spans), "Missing C4 overlap")
    after = metrics()
    stats = spec_bench.delta(before, after, 4*rounds, True)
    require(stats["preemptions"] == 0, "Preemption or counter reset during smoke test")
    verified = [stats.get(f"verified_pos{i}", -1) for i in range(7)]
    require(stats["steps"] >= verified[0] and verified == sorted(verified, reverse=True)
            and sum(verified) == stats["verified"] and min(verified) > 0
            and all(v >= stats[f"pos{i}"] for i, v in enumerate(verified)),
            "Missing or inconsistent verification across the seven proposals")
    require(stats["verified"] > stats["accepted"], "Expected at least one rejected proposal")
    with fetch("/health") as response:
        require(response.status == 200, "Server unhealthy after probe")
    return stats


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", type=int, default=8000)
    cli.add_argument("--rounds", type=int, default=1)
    args = cli.parse_args()
    if not 1 <= args.port <= 65535 or not 1 <= args.rounds <= 100:
        cli.error("Use a valid port and 1–100 rounds")
    print(json.dumps(check(args.port, args.rounds), indent=2))
