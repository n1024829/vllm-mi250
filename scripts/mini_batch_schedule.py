"""CPU probe of Mini's native vLLM batch schedule. No server or model imports."""
import argparse
import ast
from pathlib import Path
from random import Random
from types import SimpleNamespace as NS

from cdna2.io import read, save, sha
from scripts import mini_width_schedule as pinned
from scripts.dspark_pair import require
from scripts.mini_adaptive import development_cases
from scripts.mini_batch_sites import SCHEDULE
from scripts.mini_load import distribution

SEED = 181218
ORDERS = 1000


def selection(root):
    """Extract the two statements choosing next K inside the pinned Scheduler.schedule."""
    fn = pinned.method(root, "v1/core/sched/scheduler.py", "Scheduler", "schedule")
    start, = [i for i, node in enumerate(fn.body) if isinstance(node, ast.Assign)
              and ast.unparse(node.targets[0]) == "num_spec_tokens_to_schedule"]
    tree = ast.parse("def select(self, num_scheduled_tokens): return num_spec_tokens_to_schedule")
    tree.body[0].body[:0] = fn.body[start:start+2]
    env = {}
    exec(compile(tree, "<vllm batch selection>", "exec"), env)
    return env["select"]


def transitions(api, select, lookup):
    """Keep survivors across changes. Fresh requests finish prefill on their first step."""
    checked = []
    for before in range(1, 5):
        for after in range(1, 5):
            scheduler = api.scheduler()
            scheduler.num_sampled_tokens_per_step = scheduler.decode_stagger = 1
            scheduler.dynamic_sd_lookup, scheduler.num_spec_tokens = lookup, 7
            scheduler.requests = {}
            for i, count in enumerate((before, after, after)):
                scheduler.current_step = i
                prior = scheduler.requests
                scheduler.requests = {j: prior[j] if j in prior else NS(
                    is_prefill_chunk=False, num_output_placeholders=0, num_output_placeholder_steps=0,
                    spec_token_ids=[]) for j in range(count)}
                incoming = {j: r.spec_token_ids for j, r in scheduler.requests.items() if j in prior}
                # Count scheduled requests, including admissions, not tokens or only decode rows.
                sizes = {j: len(incoming[j])+1 if j in incoming else 32 for j in scheduler.requests}
                k = select(scheduler, sizes)
                assert k == (7 if count <= 2 else 4)
                if i:
                    assert all(len(tokens) == lookup[len(prior)] for tokens in incoming.values())
                old = {j: r.num_output_placeholders for j, r in scheduler.requests.items()}
                step = NS(scheduled_spec_decode_tokens=incoming, num_scheduled_tokens=sizes,
                          num_spec_tokens_to_schedule=k, pending_structured_output_tokens=False,
                          has_structured_output_spec_decode=False, has_structured_output_requests=False)
                scheduler._update_after_schedule(step)
                for j, req in scheduler.requests.items():
                    assert req.num_output_placeholders == old[j]+1+len(incoming.get(j, ()))
                    assert req.spec_token_ids == [-1]*k
                if i == 1:
                    checked.append(dict(before=before, after=after, incoming=len(incoming[0]), next_k=k))
    return checked


def simulate(order, clients, lookup):
    """One prefill step per arrival, immediate refill, no padding or lookahead past finish.

    Each job is a vector of accepted prefix lengths from the seven-token draft.
    The first output comes from prefill. Survivors verify the previous step's K.
    """
    require(1 <= clients < len(lookup) and order and all(order), "Invalid load or empty continuation")
    pending = list(reversed(order))
    active = []
    rounds = rows = emitted = four = mixed = 0
    previous = 0
    while pending or active:
        arrivals = min(clients-len(active), len(pending))
        k = lookup[len(active)+arrivals]
        if active:
            rounds += 1
            mixed += bool(arrivals)
            rows += len(active)*(1+previous)
            four += previous == 4
        survivors = []
        for matches, pos in active:
            advance = min(1+min(previous, matches[pos]), len(matches)-pos)
            emitted += advance
            if pos+advance < len(matches):
                survivors.append((matches, pos+advance))
        for _ in range(arrivals):
            survivors.append((pending.pop(), 0))
        active, previous = survivors, k
    require(emitted == sum(map(len, order)), "Lost continuation tokens")
    return dict(decode_steps=rounds, mixed_steps=mixed, four_steps=four,
                verification_rows=rows, continuation_tokens=emitted)


def run(root, width, target):
    api = pinned.upstream(root)
    select = selection(root)
    params = dict(num_speculative_tokens=7, num_speculative_tokens_per_batch_size=SCHEDULE)
    lookup, graph = pinned.dimensions(api, params, 4)
    assert lookup[1:] == [7, 7, 4, 4] and graph == {8: 2, 5: 4}
    checks = transitions(api, select, lookup)
    _, cases = development_cases(read(width), target)
    jobs = [tuple(p["seven"] for p in points) for points in cases.values()]
    rng = Random(SEED)
    orders = [rng.sample(jobs, len(jobs)) for _ in range(ORDERS)]
    results = {}
    for clients in (1, 2, 4):
        arms = {}
        for name, schedule in (("seven", [0]+[7]*4), ("batch", lookup), ("trim4", [0]+[4]*4)):
            trials = [simulate(order, clients, schedule) for order in orders]
            arms[name] = {key: distribution(t[key] for t in trials) for key in trials[0]}
        if clients <= 2:
            assert arms["seven"] == arms["batch"]
        results[str(clients)] = arms
    return dict(device_execution=False, simulated=True, vllm_python_sha256=api.fingerprint,
                width_sha256=sha(width), target_sha256=sha(target), schedule=SCHEDULE,
                capture_query_len_to_max_requests=graph, transitions=checks, orders=ORDERS, seed=SEED,
                prompts=len(jobs), offsets=sum(map(len, jobs)), refill=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("upstream", "width", "target", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "Choose a fresh result")
    result = run(args.upstream, args.width, args.target)
    save(args.output, result)
    print(result["refill"]["4"])
