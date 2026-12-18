"""Closed-loop Mini load generator and reductions. Importing this module does no I/O."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import chain
import json
import math
from random import Random
from statistics import median
from threading import Barrier, Event, Lock
import time
import urllib.request

from cdna2 import serve
from cdna2.io import digest
from scripts import dspark_device, dspark_pair, mini_dspark_bench
from scripts.dspark_pair import require

LOADS = (1, 2, 4)
LENGTHS = (512, 768, 1024, 4096, 8192)
SEEDS = (181221, 181222)


def workloads(inputs, kind, clients, *, length=1024):
    """One unique prompt per admission lets the verifier join out-of-order streams."""
    require(clients in LOADS, "Expected one, two or four clients")
    if kind == "application":
        cases = inputs["cases"]
        require(digest(cases) == dspark_pair.CASES_SHA, "Changed native cases")
        return [cases[name] for name in chain.from_iterable(mini_dspark_bench.GROUPS)]
    if kind == "prefill":
        require(clients == 1 and length in LENGTHS, "Invalid prefill probe")
        count, cap = 1, 32
    elif kind == "profile":
        require(clients in (1, 4) and length == 64, "Invalid profiling load")
        count, cap = clients, 64
    else:
        require(kind in ("fixed", "warmup") and length == 1024, "Invalid decode workload")
        count, cap = (16, 256) if kind == "fixed" else (clients, 96)
    history = inputs["history"]
    result = []
    for i in range(count):
        # Replace just the last 32 tokens with a distinct locked branch.
        prefix = history[i*length:(i+1)*length-32]
        tokens = prefix + inputs["turns"][i][-32:]
        require(len(tokens) == length, "Incomplete source")
        result.append(dict(input_ids=tokens, max_tokens=cap))
    require(len({digest(r["input_ids"]) for r in result}) == count, "Duplicate stream inputs")
    return result


def fetch(item, seed, fixed, sampled):
    body = mini_dspark_bench.request(item, seed, fixed=fixed)
    if not sampled:
        body["temperature"] = 0.
    req = urllib.request.Request(serve.ADDRESS+"/v1/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as stream:
        return dspark_device.parse(stream, start, record_events=True)


def pump(items, clients, send, *, grouped=False):
    """The optional matched control waits for the slowest stream in each group."""
    require(clients in LOADS and len(items) >= clients, "Invalid stream count")
    if grouped:
        require(len(items) % clients == 0, "Incomplete control group")
    ready, cancel, lock = Barrier(clients, timeout=300), Event(), Lock()
    waiting = iter(range(clients, len(items)))
    results = [None]*len(items)

    def client(index):
        ready.wait(timeout=20)
        while index is not None and not cancel.is_set():
            try:
                results[index] = send(items[index], index)
            except BaseException:
                cancel.set()
                ready.abort()
                raise
            if grouped:
                index += clients
                if index >= len(items):
                    break
                ready.wait()
                continue
            with lock:
                index = next(waiting, None)

    with ThreadPoolExecutor(max_workers=clients) as pool:
        list(pool.map(client, range(clients)))
    require(all(results), "Missing streams")
    return results


def validate(item, row, fixed):
    count = row["completion_tokens"]
    require(row["done"] is True and item["input_ids"] == row["prompt_token_ids"]
            and row["prompt_tokens"] == len(item["input_ids"]) and 1 < count == len(row["output_token_ids"])
            and all(type(t) is int and 0 <= t < 200058 for t in row["output_token_ids"])
            and 0 <= row["start"] < row["first"] < row["last"] <= row["end"] < math.inf,
            "Invalid stream timings or tokens")
    times = row["timeline"]
    require(len(times) == row["events"] and times[0][0] == row["first"] and times[-1][0] == row["last"]
            and times[0][1] == row["first_event_tokens"] == 1
            and all(math.isfinite(t) and type(n) is int and n > 0 for t, n in times)
            and sum(n for t, n in times) == count
            and all(t[0] <= u[0] for t, u in zip(times, times[1:])), "Invalid token timeline")
    if fixed:
        require(count == item["max_tokens"] and row["finish"] == "length", "Incomplete fixed stream")
    else:
        dspark_pair.stream(item, row)


def distribution(values):
    values = sorted(values)
    return dict(median=median(values), p95=values[math.ceil(.95*len(values))-1])


def overlap(streams, clients, start, end, first, last):
    edges = [(start, 0), (end, 0)]
    for r in streams:
        lo, hi = max(start, r[first]), min(end, r[last])
        if hi > lo:
            edges.extend([(lo, 1), (hi, -1)])
    active, prev = 0, start
    spans = [0.]*(clients+1)
    for t, delta in sorted(edges):
        spans[active] += t-prev
        active += delta
        require(0 <= active <= clients, "Unexpected simultaneous streams")
        prev = t
    return [s/(end-start) for s in spans]


def summarize(streams, clients, *, grouped=False):
    begin, end = min(r["start"] for r in streams), max(r["end"] for r in streams)
    tokens = sum(r["completion_tokens"] for r in streams)
    decode = overlap(streams, clients, begin, end, "first", "last")
    require(decode[-1] > 0, "No simultaneous decode")
    ret = dict(requests=len(streams), clients=clients, wall_s=end-begin, output_tokens=tokens,
               completed=sum(r["finish"] == "stop" for r in streams), aggregate_tps=tokens/(end-begin),
               ttft_s=distribution(r["first"]-r["start"] for r in streams),
               elapsed_s=distribution(r["end"]-r["start"] for r in streams),
               decode_tps=distribution((r["completion_tokens"]-1)/(r["last"]-r["first"]) for r in streams),
               decode_fraction=decode)
    # Use actual arrival events. Never multiply median per-user rates by N.
    # Exclude ramp and final drain, including neither boundary event.
    if grouped:
        require(all(min(r["start"] for r in streams[i:i+clients]) >=
                    max(r["end"] for r in streams[i-clients:i])
                    for i in range(clients, len(streams), clients)), "Control groups overlapped")
    elif len(streams) > clients:
        lo, hi = max(r["first"] for r in streams[:clients]), max(r["start"] for r in streams)
        require(hi > lo, "No refill interval")
        if clients > 1:
            require(any(max(r["end"] for r in streams[:i]) > row["start"]
                        for i, row in enumerate(streams) if i >= clients and i % clients == 0),
                    "No refill before group drain")
        emitted = sum(n for r in streams for t, n in r["timeline"] if lo < t < hi)
        require(emitted > 0, "No tokens in refill interval")
        ret.update(refill_s=hi-lo, refill_tokens=emitted, refill_tps=emitted/(hi-lo),
                   inflight_fraction=overlap(streams, clients, lo, hi, "start", "end"),
                   refill_decode_fraction=overlap(streams, clients, lo, hi, "first", "last"))
    return ret


def matrix(arm, order, *, sampled=False, profile=False):
    """Order 0/1 reverses the load sweep, keeping the same seed per matched block."""
    require(order in (0, 1), "Unknown launch order")
    if profile:
        require(arm == "bf16" and not sampled, "Separate packed profiling only")
        return [dict(kind="profile", clients=n, length=64, seed=SEEDS[0]) for n in (1, 4)]
    if arm.startswith("prefill"):
        require(not sampled, "Use greedy prefill parity")
        return [dict(kind="prefill", clients=1, length=length, seed=SEEDS[0])
                for _ in range(3) for length in LENGTHS[::1-2*order]]
    return [dict(kind=kind, clients=n, length=1024, seed=seed)
            for i, seed in enumerate(SEEDS) for n in LOADS[::1 if i == order else -1]
            for kind in ("fixed", "application")]


def replay_depth(report):
    """Compare work counts on identical CPU continuations with immediate refill and drained batches."""
    require(report["cpu_only"] and report["complete"] and len(report["cases"]) == 10, "Incomplete CPU replay")
    outputs = {}
    for key, width in (("seven", 7), ("direct", 4)):
        jobs = []
        for name, row in sorted(report["cases"].items()):
            points = row["points"]
            require(len(points)+1 == row["target"]["tokens"] and len(row["checks"][str(width)]) == 3
                    and all(v["single"] and v["matches"] for v in row["checks"][str(width)]),
                    "Changed CPU trajectory")
            offset = rounds = 0
            while offset < len(points):
                accepted = points[offset][key]
                require(0 <= accepted <= min(width, len(points)-offset), "Invalid acceptance")
                offset += accepted+1
                rounds += 1
            jobs.append(rounds)
        outputs[key] = {}
        for n in LOADS:
            rng = Random(181218)
            orders = [rng.sample(jobs, len(jobs)) for _ in range(1000)]
            durations = {}
            for policy in ("drain", "refill"):
                trials = [occupancy(order, n, policy) for order in orders]
                durations[policy] = dict(rounds=distribution(sum(h.values()) for h in trials),
                                         full_fraction=distribution(h[n]/sum(h.values()) for h in trials),
                                         verifier_rows=sum(jobs)*(width+1))
            outputs[key][str(n)] = durations
    return dict(device_execution=False, assumptions="Equal duration rounds. No prefill or host costs.",
                orders=1000, seed=181218, offsets=sum(len(r["points"]) for r in report["cases"].values()),
                arms=outputs)


def occupancy(order, clients, policy):
    require(order and clients in LOADS and policy in ("drain", "refill")
            and all(type(t) is int and t > 0 for t in order), "Unexpected simulation")
    pending = list(reversed(order))
    active, histogram = [], Counter()
    while active or pending:
        if not active or policy == "refill":
            while pending and len(active) < clients:
                active.append(pending.pop())
        histogram[len(active)] += 1
        active = [v-1 for v in active if v > 1]
    return histogram
