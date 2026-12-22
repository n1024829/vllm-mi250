"""Unfused four-slot capacity gate followed by paired warm graph scheduling measurements."""

import math
import os
import time
from statistics import median
from unittest.mock import patch

from scripts import nano_c4_campaign as c
from vllm_cdna2.io import digest, read, save, sha
from vllm_cdna2.models.mistral5_nano import performance
from vllm_cdna2.models.mistral5_nano import qualification as q
from vllm_cdna2.models.mistral5_nano import qualification_worker as worker
from vllm_cdna2.models.mistral5_nano.nano_full import CASES, require

ARMS = ("serial-1", "concurrent-1", "concurrent-2", "serial-2")
STAGES = ("eager", "graph", *ARMS, "restore")


def gate(summary, manifest, wheel):
    require(
        summary.get("passed") is True
        and summary.get("rollback") is True
        and summary.get("stages") == list(c.STAGES)
        and summary.get("writer_policy") == "off"
        and summary.get("manifest") == manifest
        and summary.get("wheel") == wheel,
        "Run the full graph campaign on this build first",
    )


def sample(engine, expected, names, tag, clock=time.perf_counter):
    arrivals = {}
    completed = {}
    live = {}
    start = clock()
    for name in names:
        rid = f"{tag}-{name}"
        live[rid] = name
        engine.add_request(
            rid,
            {"prompt_token_ids": CASES[name][1].copy()},
            worker.sampling(len(expected[name]["tokens"]), scored=False),
        )
    overlap = False
    while engine.has_unfinished_requests():
        batch = engine.step()
        now = clock() - start
        active = set()
        for response in batch:
            name = live[response.request_id]
            (out,) = response.outputs
            tokens = list(out.token_ids)
            require(
                list(response.prompt_token_ids) == CASES[name][1]
                and tokens == expected[name]["tokens"][: len(tokens)],
                "Wrong request or tokens",
            )
            if tokens:
                active.add(name)
                arrivals.setdefault(name, now)
            if response.finished:
                require(
                    tokens == expected[name]["tokens"] and out.finish_reason == expected[name]["finish"],
                    "Wrong timed completion",
                )
                ttft = arrivals[name]
                require(0 < ttft < now, "Missing timed decode")
                completed[name] = dict(ttft=ttft, elapsed=now, decode_tps=(len(tokens) - 1) / (now - ttft))
                del live[response.request_id]
        overlap |= len(active) == len(names)
    require(not live and overlap and set(completed) == set(names), "No simultaneous work")
    return completed


def trial(engine, target, torch, expected, names, concurrent, tag):
    c.reset(engine, target)
    graph = target.decode_graph
    rows = 4 if concurrent else 1
    prior = graph.body_replays[rows], graph.head_replays[rows]
    captured = graph.body_captures, graph.head_captures
    torch.cuda.synchronize()
    start = time.perf_counter()
    users = {}
    for i, group in enumerate([names] if concurrent else [[name] for name in names]):
        users.update(sample(engine, expected, group, f"{tag}-{i}"))
    torch.cuda.synchronize()
    duration = time.perf_counter() - start
    total = sum(len(expected[n]["tokens"]) for n in names)
    delta = [graph.body_replays[rows] - prior[0], graph.head_replays[rows] - prior[1]]
    require(
        delta == [(total - 4) // rows] * 2 and captured == (graph.body_captures, graph.head_captures),
        "Missing steady body or vocabulary replay",
    )
    return dict(users=users, aggregate_tps=total / duration, seconds=duration, replays=delta)


def stats(values):
    values = sorted(values)
    require(len(values) == q.REPEATS and all(math.isfinite(x) and x > 0 for x in values), "Invalid timing")
    return dict(median=median(values), minimum=values[0], maximum=values[-1])


def summarize(rows):
    return dict(
        aggregate_tps=stats([r["aggregate_tps"] for r in rows]),
        seconds=stats([r["seconds"] for r in rows]),
        users={
            name: {
                key: stats([r["users"][name][key] for r in rows]) for key in ("ttft", "elapsed", "decode_tps")
            }
            for name in c.NAMES
        },
    )


def reference(llm, target, torch, expected, eager):
    engine = llm.llm_engine
    require(
        (target.decode_graph is None) == eager
        and target.prefill
        and not getattr(target, "fusion_policy", None),
        "Wrong unfused control",
    )
    counts = [0]
    ordered = target.model.ordered
    original = ordered.wide_write

    def observe(streams, *args, **kwargs):
        if len(streams) == 4:
            counts[0] += 1
        return original(streams, *args, **kwargs)

    signatures = []
    with patch.object(ordered, "wide_write", observe):
        for i, names in enumerate((c.NAMES, c.NAMES[::-1])):
            c.reset(engine, target)
            before = performance.counters(target)
            prior = counts[0]
            result = worker.simultaneous(engine, {n: CASES[n][1] for n in names}, expected, f"parity-{i}")
            require(
                performance.counters(target)[0] > before[0] if not eager else counts[0] > prior,
                "No executed control",
            )
            signatures.append({name: digest(v["tokens"]) for name, v in result.items()})
        c.reset(engine, target)
        refill = c.drain_refill(engine, expected, c.NAMES)
        c.reset(engine, target)
        before = performance.counters(target)
        long = worker.nf_generate_boundary(engine, "capacity")
        require(digest(long["tokens"]) == performance.BOUNDARY_OUTPUT, "Boundary changed")
        c.reset(engine, target)
        mixed = {name: CASES[name][1] for name in c.NAMES[:3]}
        mixed["boundary"] = q.boundaries()
        seen = worker.simultaneous(
            engine, mixed, {**expected, "boundary": long}, "mixed", limit_case="boundary"
        )
        q.check_pair(seen["boundary"], long)
        performance.dispatch("prefill" if eager else "combined", before, performance.counters(target))
    require(signatures[0] == signatures[1] and counts[0] > 0, "Unfused writer or order mismatch")
    return dict(
        signatures=signatures[0], refill=refill, writer_calls=counts[0], boundary=digest(long["tokens"])
    )


def stage(args):
    arm = args.stage
    eager = arm == "eager"
    slots = 2 if arm == "restore" else 4
    c.configure(slots, "prefill" if eager else "combined")
    os.environ["VLLM_CDNA2_NANO_C4_REFERENCE"] = str(int(eager))
    original, expected, _ = c.inputs(args)
    llm, target, torch = c.open_engine(args.model, slots)
    if arm == "restore":
        report = c.restore(llm, target, original)
    elif arm in ("eager", "graph"):
        report = reference(llm, target, torch, expected, eager)
    else:
        names = c.NAMES if arm.endswith("1") else c.NAMES[::-1]
        concurrent = arm.startswith("concurrent")
        engine = llm.llm_engine
        c.reset(engine, target)
        require(
            target.decode_graph.max_rows == 4 and not getattr(target, "fusion_policy", None),
            "Unexpected capture settings",
        )
        if concurrent:
            worker.simultaneous(engine, {n: CASES[n][1] for n in names}, expected, "warm")
        else:
            for name in names:
                q.check_pair(
                    c.solo(engine, CASES[name][1], "warm-" + name, len(expected[name]["tokens"])),
                    expected[name],
                )
        rows = [
            trial(engine, target, torch, expected, names, concurrent, f"trial-{i}") for i in range(q.REPEATS)
        ]
        report = dict(trials=rows, statistics=summarize(rows))
    report.update(
        stage=arm,
        manifest=args.manifest,
        memory=c.accounting(target, torch),
        device=torch.cuda.get_device_name(0),
    )
    save(args.out / arm / "result.json", report)


def run(args):
    wheel = sha(next(args.kit.glob("*.whl")))
    gate(read(args.graph_summary), args.manifest, wheel)
    args.out.mkdir(parents=True)
    reports = {}
    for arm in STAGES:
        result = c.launch("scripts.nano_c4_reference", args, arm)
        require(result["stage"] == arm and result["manifest"] == args.manifest, "Changed stage")
        reports[arm] = result
        if arm != "eager":
            require(result["device"] == reports["eager"]["device"], "Changed device")
        if arm == "graph":
            for field in ("signatures", "boundary", "refill"):
                require(result[field] == reports["eager"][field], "Graph differs from eager")
        if arm in ARMS:
            require(summarize(result["trials"]) == result["statistics"], "Incomplete timing")
    require(reports["restore"]["rollback"], "Missing rollback")
    save(
        args.out / "summary.json",
        dict(
            passed=True,
            rollback=True,
            manifest=args.manifest,
            wheel=wheel,
            orders=[["serial", "concurrent"], ["concurrent", "serial"]],
            results={
                name: dict(statistics=reports[name]["statistics"], memory=reports[name]["memory"])
                for name in ARMS
            },
        ),
    )


if __name__ == "__main__":
    p = c.parser(STAGES)
    p.add_argument("--graph-summary", type=c.Path)
    args = p.parse_args()
    if args.stage:
        stage(args)
    elif args.graph_summary:
        run(args)
    else:
        p.error("--graph-summary is required")
