"""Two-replica Small checks. Default to mock streams. --live needs both evidence directories."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import json
from pathlib import Path
from threading import Barrier
from time import monotonic

from .io import digest, read, save, sha
from .layouts import SMALL
from .small_cache import INPUT
from .small_service import PORTS, assess

MANIFEST = "d70d71725c69eebcb7e8075df85e5e2e093a4b28081501d079fde6740b424162"


def prepare(root, users, length, pressure):
    if users not in (4, 6, 8) or length not in (4096, INPUT) or sha(root/"manifest.json") != MANIFEST:
        raise ValueError("Expected the pinned Small retrieval fixtures and load sizes")
    cases = [c for c in read(root/"manifest.json")["cases"] if c["prompt_tokens"] == length]
    jobs = []
    for case in cases[:users]:
        path = root/case["file"]
        if sha(path) != case["request_sha256"]:
            raise ValueError(f"Modified prompt: {path.name}")
        request = read(path)
        request.update(stream_options=dict(include_usage=True), return_token_ids=True, seed=7)
        if pressure:
            request.update(min_tokens=request["max_tokens"], ignore_eos=True)
        foreign = [c["answer"] for c in cases if c != case]
        jobs.append((case, request, foreign))
    return jobs


def mock(case, request, ids):
    """Exercise the streaming parser with the actual independently rendered prompt IDs."""
    size = request.get("min_tokens", 3)
    events = [
        dict(prompt_token_ids=ids, choices=[dict(index=0, delta=dict(role="assistant"))]),
        dict(choices=[dict(index=0, delta=dict(content=case["answer"]), token_ids=[123]*size,
                           finish_reason="length" if "min_tokens" in request else "stop")]),
        dict(choices=[], usage=dict(prompt_tokens=len(ids), completion_tokens=size)),
    ]
    for event in events:
        yield b"data: " + json.dumps(dict(event, id="mock-"+str(case["user"]), model=SMALL)).encode()
    yield b"data: [DONE]"


def parse(lines, case, request, foreign):
    content, tokens, times = [], [], []
    usage = finish = identity = prompt = None
    done = False
    for line in lines:
        line = line.strip()
        if not line or line.startswith(b":"):
            continue
        if line == b"data: [DONE]":
            done = True
            break
        if not line.startswith(b"data:"):
            raise ValueError("Malformed stream")
        event = json.loads(line[5:])
        identity = identity or event.get("id")
        if not identity or event.get("id") != identity or event.get("model") != SMALL or event.get("error"):
            raise ValueError("Wrong response identity or streaming error")
        ids = event.get("prompt_token_ids")
        if ids is not None:
            if prompt or len(ids) != case["prompt_tokens"] or digest(ids) != case["token_sha256"]:
                raise ValueError("Server rendered a different prompt or restarted")
            prompt = case["token_sha256"]
        usage = event.get("usage") or usage
        for choice in event["choices"]:
            if finish or choice["index"] != 0 or choice["delta"].get("tool_calls"):
                raise ValueError("Unexpected stream choice")
            if choice.get("token_ids"):
                times.append(monotonic())
                tokens.extend(choice["token_ids"])
            content.append(choice["delta"].get("content") or "")
            finish = choice.get("finish_reason")
    if (not done or not prompt or not usage or not 0 < len(tokens) <= request["max_tokens"]
            or usage.get("prompt_tokens") != case["prompt_tokens"]
            or usage.get("completion_tokens") != len(tokens)):
        raise ValueError("Incomplete stream or inconsistent token accounting")
    text = "".join(content).strip()
    if "min_tokens" in request:
        if finish != "length" or len(tokens) != request["max_tokens"]:
            raise ValueError("Pressure run ended early")
    elif any(code in text for code in foreign):
        raise ValueError(f"User {case['user']} returned a different user's key")
    elif finish != "stop" or text != case["answer"]:
        raise ValueError(f"Incorrect or truncated answer for user {case['user']}")
    return dict(user=case["user"], replica=(case["user"]-1)%2, response=identity,
                prompt_sha256=prompt, input=case["prompt_tokens"], output=len(tokens),
                output_sha256=digest(tokens), first=times[0], last=times[-1],
                longest_gap_s=max((b-a for a,b in zip(times,times[1:])), default=0))


def schedule(rows, steps):
    """Check exact scheduler coverage in a quiet, cold-cache server log slice."""
    expected = {r["prompt_sha256"]: r["input"]+r["output"]-1 for r in rows}
    if len(expected) != len(rows) or not rows:
        raise ValueError("Duplicate or missing clients")
    seen, ends = {}, {}
    low = peak = 0
    for step in steps:
        if step["preempted"] or step["evictions"] or step["free"] < 0:
            raise ValueError("Preemption, eviction or invalid free block count")
        low = min(low, step["free"]) if seen else step["free"]
        for key, value in step["new"].items():
            if key in seen or value in seen.values() or value not in expected:
                raise ValueError("Unexpected traffic or restarted request")
            seen[key] = value
        for key, count in step["tokens"].items():
            if key not in seen or count < 1 or step["starts"][key] != ends.get(key, 0):
                raise ValueError("Scheduling gap or recomputation")
            ends[key] = step["starts"][key]+count
        peak = max(peak, len(step["tokens"]))
    if {seen[key]: end for key, end in ends.items()} != expected:
        raise ValueError("Incomplete scheduling evidence")
    return dict(max_in_same_step=peak, all_scheduled_together=peak == len(rows), min_free_blocks=low)


def run(root, users, length, pressure=False, live=None, serial=False):
    jobs = prepare(root, users, length, pressure)
    gate = None if serial else Barrier(users, timeout=60)
    logs = []
    if live:
        for replica, path in enumerate(live):
            profile = read(path/"profile.json")
            if (assess(path)["replica"] != replica or profile["users"] != users
                    or profile["prefix_cache"] or profile["async_scheduling"]):
                raise ValueError("Use matching synchronous replicas with prefix caching off")
            log = path/"schedule.jsonl"
            logs.append((log, log.stat().st_size if log.exists() else 0))

    def execute(job):
        case, request, foreign = job
        body = json.dumps(request).encode()
        if gate:
            gate.wait()
        if not live:
            stream = mock(case, request, read(root/(case["file"]+".ids")))
            row = parse(stream, case, request, foreign)
            for k in ("first", "last", "longest_gap_s"):
                row.pop(k)
            return row
        port = PORTS[(case["user"]-1)%2]
        conn = HTTPConnection("127.0.0.1", port, timeout=7200)
        start = monotonic()
        try:
            conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
            with conn.getresponse() as response:
                if response.status != 200:
                    raise ValueError(f"HTTP {response.status} for user {case['user']}")
                row = parse(response, case, request, foreign)
            duration = row["last"] - row["first"]
            return dict(row, start=start, end=monotonic(), ttft_s=row["first"]-start,
                        decode_tokens_s=(row["output"]-1)/duration if duration > 0 else None)
        finally:
            conn.close()

    with ThreadPoolExecutor(max_workers=1 if serial else users) as workers:
        rows = list(workers.map(execute, jobs))
    report = dict(simulated=not live, qualified=False, users=users, length=length, serial=serial,
                  mode="pressure" if pressure else "retrieval", rows=rows)
    if live:
        coverage = []
        for replica, (log, offset) in enumerate(logs):
            with log.open("rb") as handle:
                handle.seek(offset)
                coverage.append(schedule([r for r in rows if r["replica"] == replica],
                                         (json.loads(line) for line in handle)))
        seconds = max(r["end"] for r in rows)-min(r["start"] for r in rows)
        report.update(scheduler=coverage, elapsed_s=seconds,
                      worst_ttft_s=max(r["ttft_s"] for r in rows),
                      aggregate_output_tokens_s=sum(r["output"] for r in rows)/seconds,
                      all_streams_overlap=max(r["first"] for r in rows) < min(r["last"] for r in rows))
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("fixtures", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--users", type=int, choices=(4, 6, 8), default=4)
    cli.add_argument("--length", type=int, choices=(4096, INPUT), default=4096)
    cli.add_argument("--pressure", action="store_true", help="Force full output budget, skip accuracy scoring")
    cli.add_argument("--live", type=Path, nargs=2, metavar=("REPLICA0", "REPLICA1"))
    cli.add_argument("--serial", action="store_true")
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a fresh output path")
    result = run(args.fixtures, args.users, args.length, args.pressure, args.live, args.serial)
    save(args.output, result)
    if args.live and args.pressure and not args.serial and (
            not result["all_streams_overlap"] or not all(c["all_scheduled_together"] for c in result["scheduler"])):
        cli.error("Full concurrency not observed. Inspect the saved report.")
    print({k: v for k,v in result.items() if k != "rows"})
