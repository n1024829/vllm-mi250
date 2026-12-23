"""Sealed model-level M2.26 comparison. CPU admission, fresh processes on one assigned die."""

import argparse
import math
import multiprocessing
import os
import re
import time
from pathlib import Path

from vllm_cdna2.io import digest, read, save, sha
from vllm_cdna2.models.mistral5_nano import finalist_model as fm
from vllm_cdna2.models.mistral5_nano import finalists, performance, run_4k
from vllm_cdna2.models.mistral5_nano import nano_full as nf
from vllm_cdna2.models.mistral5_nano import qualification as q
from vllm_cdna2.models.mistral5_nano import qualification_worker as worker
from vllm_cdna2.models.mistral5_nano.nano_full import require

FOUR = ("english", "code", "french", "maths")
# M2.26 uses the refreshed row-major screen. Keep the original component pin independent.
MODEL_SCREEN = "040a6a9b4600e60014fa189afac2ad5563f8e901332a975aa6a424911e129c7d"


def model_schedule(report):
    require(digest(report) == MODEL_SCREEN, "Expected the verified M2.26 model screen")
    root = Path(__file__).resolve().parents[2]
    for source, expected in report["sources"].items():
        require(sha(root / source) == expected, f"Screened source changed: {source}")
    return finalists.design(report)


def admission(name, report, capacity, graph):
    rows, key = fm.PLANS[name]
    screened = model_schedule(report)["plans"][key]["settings"]
    plan = fm.select(name, c4=rows == 4, graph=True, prefill=True, fusion="off")
    for op in finalists.OPS:
        choice = plan.choice(op)
        require(screened[op] == vars(choice), "Unscreened launch arguments")
    if rows == 4:
        for receipt in (capacity, graph):
            require(
                receipt
                and receipt["passed"] is True
                and receipt["rollback"] is True
                and all(re.fullmatch("[0-9a-f]{64}", receipt[k]) for k in ("manifest", "wheel")),
                "Missing M2.19 or M2.29 evidence",
            )
        require(
            capacity.get("orders") == [["serial", "concurrent"], ["concurrent", "serial"]]
            and graph.get("stages") == ["first", "reverse", "http-four", "restore", "http-two"]
            and all(capacity[k] == graph[k] for k in ("manifest", "wheel"))
            and digest(capacity) != digest(graph),
            "Expected independent C4 evidence",
        )
    return plan


def counters(target, rows):
    graph = target.decode_graph
    current = getattr(target.model.ordered, "finalist", None)
    return [
        graph.body_replays[rows],
        graph.head_replays[rows],
        current.replays if current else 0,
        current.captures if current else 0,
    ]


def check_delta(start, end, *, selected, cold):
    body, head, replay, capture = [b - a for a, b in zip(start, end, strict=True)]
    steps = q.DECISIONS - 1 - int(cold)
    require(
        (body, head, replay, capture) == (steps, steps, steps if selected else 0, int(cold and selected)),
        "Missing warm replay or unexpected graph capture",
    )
    return dict(body=body, head=head, finalist=replay, captures=capture)


class RouteEngine:
    """Instrument only the parity worker. Graph replay refreshes stable IDs on each step."""

    def __init__(self, engine, target, rows):
        import torch

        self.add_request = engine.add_request
        self.has_unfinished_requests = engine.has_unfinished_requests
        self.advance = engine.step
        self.graph = target.decode_graph
        self.graph.invalidate()
        self.rows = rows
        self.records = []
        self.index = 0
        self.ids = torch.empty((28 * rows, 10), dtype=torch.int32, device="cuda")
        project = target.model.ordered.project

        def observe(x, w, s, ids, out, mode, *, repeat=1, routing=None):
            if mode == "packed" and repeat == 10 and len(ids) == 1:
                self.ids[self.index].copy_(ids[0])
                self.index = (self.index + 1) % len(self.ids)
            return project(x, w, s, ids, out, mode, repeat=repeat, routing=routing)

        target.model.ordered.project = observe

    def step(self):
        self.index = 0
        self.ids.fill_(-1)
        before = self.graph.body_replays[self.rows]
        result = self.advance()
        if self.graph.body_replays[self.rows] > before:
            routes = self.ids.tolist()
            require(
                all(0 <= min(ids) and max(ids) < 512 and len(set(ids)) == 10 for ids in routes), "Route drift"
            )
            self.records.append(digest(routes))
        return result


def batches(rows):
    return [FOUR] if rows == 4 else [(name,) for name in q.TIMED]


def timed(engine, names, expected, tag, sync):
    ids = {f"{tag}-{name}": name for name in names}
    samples = {name: [] for name in names}
    completed = set()
    params = worker.sampling(q.DECISIONS, scored=False)
    sync()
    start = time.perf_counter()
    for key, name in ids.items():
        engine.add_request(key, {"prompt_token_ids": nf.CASES[name][1].copy()}, params)
    while engine.has_unfinished_requests():
        batch = engine.step()
        now = time.perf_counter() - start
        require(
            len(batch) == len(ids) and {r.request_id for r in batch} == ids.keys(), "Incomplete timed batch"
        )
        for row in batch:
            name = ids[row.request_id]
            (output,) = row.outputs
            samples[name].append(now)
            length = len(samples[name])
            require(
                list(row.prompt_token_ids) == nf.CASES[name][1]
                and list(output.token_ids) == expected[name]["tokens"][:length]
                and len(output.token_ids) == length
                and name not in completed,
                "Different timed prompts or outputs",
            )
            if row.finished:
                require(
                    length == q.DECISIONS and output.finish_reason == expected[name]["finish"],
                    "Different stop",
                )
                completed.add(name)
    sync()
    elapsed = time.perf_counter() - start
    require(completed == set(names), "Missing timed completion")
    result = {"batch_tps": len(names) * q.DECISIONS / elapsed, "elapsed": elapsed}
    for name, ts in samples.items():
        steps = sorted(b - a for a, b in zip(ts, ts[1:]))
        result[name + "_ttft"] = ts[0]
        result[name + "_decode_tps"] = len(steps) / (ts[-1] - ts[0])
        result[name + "_p95_s"] = steps[math.ceil(0.95 * len(steps)) - 1]
    return result


def run_engine(llm, plan, original, reference, *, trace, selected, sync):
    engine = llm.llm_engine
    (target,) = llm.apply_model(lambda m: m)
    rows = plan.rows
    current = getattr(target.model.ordered, "finalist", None)
    require(
        target.tp == 1
        and target.prefill
        and target.decode_graph.max_rows == rows
        and (current is not None and current.plan == plan if selected else current is None),
        "Wrong Nano model or dispatch plan",
    )

    def reset():
        require(nf.clear_state(engine, target) == 72, "Incomplete cache reset")

    def checked(engine, names, run, *, cold):
        reset()
        start = counters(target, rows)
        prompts = {k: nf.CASES[k][1] for k in names}
        result = worker.simultaneous(engine, prompts, reference, run)
        for name, row in result.items():
            q.check_pair(q.prefix(row), original[name])
        return check_delta(start, counters(target, rows), selected=selected, cold=cold)

    report = {"dispatch": []}
    if trace:
        reset()
        base = target.model.ordered.prefill_count
        boundary = worker.nf_generate_boundary(engine, "limit")
        require(
            digest(boundary["tokens"]) == performance.BOUNDARY_OUTPUT
            and target.model.ordered.prefill_count > base,
            "Boundary or prefill dispatch drift",
        )
        report["boundary"] = {k: boundary[k] for k in ("tokens", "finish", "scores")}
        # Force a 2,048-key graph on the actual selected row count. Keep all
        # prompts within a single scheduler chunk so every decode is concurrent.
        reset()
        long_prompt = q.boundaries()[:257]
        solo = nf.generate(engine, long_prompt, "solo257", worker.sampling(8, ignore_eos=True))
        require(len(solo["tokens"]) == 8 and solo["finish"] == "length", "Incomplete 257-key check")
        reset()
        target.decode_graph.invalidate()
        start = counters(target, rows)
        mixed = {"long": long_prompt, **{n: nf.CASES[n][1] for n in FOUR[1:rows]}}
        observed = worker.simultaneous(engine, mixed, dict(original, long=solo), "wide", limit_case="long")
        report["wide"] = observed["long"]
        end = counters(target, rows)
        require(
            [b - a for a, b in zip(start, end, strict=True)] == [6, 6, 6 if selected else 0, int(selected)],
            "Expected six wide replays",
        )
        recorder = RouteEngine(engine, target, rows)
        groups = [FOUR, ("json",)] if rows == 4 else [(n,) for n in nf.CASES]
        for turn in (0, 1):
            for group in groups:
                names = group[::-1] if turn else group
                if rows == len(names):
                    # Evict here to force a new warmup and capture in both orders.
                    target.decode_graph.invalidate()
                    report["dispatch"].append(checked(recorder, names, f"{turn}-{names[0]}", cold=True))
                else:
                    reset()
                    actual = nf.generate(
                        engine,
                        nf.CASES["json"][1],
                        f"json-{turn}",
                        worker.sampling(q.DECISIONS),
                        cap=q.DECISIONS,
                    )
                    q.check_pair(actual, reference["json"])
                    q.check_pair(q.prefix(actual), original["json"])
        require(len(recorder.records) == len(report["dispatch"]) * (q.DECISIONS - 2), "Missing replay routes")
        report["routes"] = digest(recorder.records)
        report["decisions"] = 2 * sum(len(r["tokens"]) for r in reference.values())
    else:
        report["timing"] = {}
        for i, names in enumerate(batches(rows)):
            report["dispatch"].append(checked(engine, names, "warm-" + names[0], cold=i == 0))
            trials = []
            for trial in range(q.REPEATS):
                reset()
                start = counters(target, rows)
                trials.append(timed(engine, names, reference, f"{names[0]}-{trial}", sync))
                report["dispatch"].append(
                    check_delta(start, counters(target, rows), selected=selected, cold=False)
                )
            report["timing"]["-".join(names)] = {
                key: q.distribution([row[key] for row in trials]) for key in trials[0]
            }
    if selected:
        report["last_bound_calls"] = dict(current.calls)
    return report


def child(args, plan, identity, path, trace, selected):
    name = plan.name if selected else "off"
    os.environ.update({k: v for k, v in run_4k.ENV.items() if k != "ROCR_VISIBLE_DEVICES"})
    os.environ.update(performance.flags("combined"))
    os.environ.update(VLLM_CDNA2_NANO_C4=str(int(plan.rows == 4)), VLLM_CDNA2_NANO_FUSION="off")
    os.environ[fm.FLAG] = name
    require(os.getenv("TRITON_INTERPRET", "0") == "0", "Interpreter cannot qualify devices")
    run_4k.verify(args.kit, args.manifest)
    original, reference = q.worker_inputs(args.kit, args.model, identity)
    import torch
    from vllm import LLM
    from vllm.plugins import load_general_plugins

    compiler = worker.check_environment(torch)
    load_general_plugins()
    settings = q.settings(args.model, 0)
    if plan.rows == 4:
        settings["max_num_seqs"] = 4
    llm = LLM(**settings)
    report = run_engine(
        llm, plan, original, reference, trace=trace, selected=selected, sync=torch.cuda.synchronize
    )
    report.update(
        name=name,
        compiler=compiler,
        hardware=torch.cuda.get_device_name(0),
        peak_bytes=torch.cuda.max_memory_allocated(),
        free_bytes=torch.cuda.mem_get_info()[0],
    )
    save(path, report)


def campaign(plan, launch):
    reports = {}
    for index, (stage, selected) in enumerate(
        (("parity", False), ("parity", True), ("AB", False), ("AB", True), ("BA", True), ("BA", False))
    ):
        name = plan.name if selected else "off"
        label = f"{stage}-{name}"
        row = launch(label, stage == "parity", selected)
        require(row["name"] == name and row["dispatch"], "Missing dispatch evidence")
        if index == 0:
            first = row
        require(
            row["hardware"] == first["hardware"] and row["compiler"] == first["compiler"], "Changed runtime"
        )
        if stage == "parity":
            require(
                row["routes"] == first["routes"] and row["decisions"] == 640,
                "Incomplete parity or route drift",
            )
            for case in ("boundary", "wide"):
                q.check_pair(row[case], first[case])
        else:
            require(set(row["timing"]) == {"-".join(names) for names in batches(plan.rows)}, "Missing timing")
        reports[label] = row
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=fm.PLANS)
    parser.add_argument("screen", type=Path)
    parser.add_argument("--capacity", type=Path)
    parser.add_argument("--graph", type=Path)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("check")
    run = sub.add_parser("run")
    run.add_argument("model", type=Path)
    run.add_argument("kit", type=Path)
    run.add_argument("manifest")
    run.add_argument("out", type=Path)
    args = parser.parse_args()
    plan = admission(
        args.name,
        read(args.screen),
        read(args.capacity) if args.capacity else None,
        read(args.graph) if args.graph else None,
    )
    print(plan, flush=True)
    if args.action == "check":
        return
    args.out.mkdir(parents=True)
    q.check_mount(args.model)
    run_4k.verify(args.kit, args.manifest)
    _, reference, identity = q.inputs(args.kit, args.model, verify=True)
    require(
        identity["reference"] == performance.REFERENCE_SHA256
        and all(len(row["tokens"]) == q.DECISIONS for row in reference.values()),
        "Need complete sealed 64-decision histories",
    )
    status = dict(
        plan=vars(plan),
        screen=MODEL_SCREEN,
        manifest=args.manifest,
        wheel=sha(args.kit / read(args.kit / "manifest.json")["wheel"]),
        checkpoint=identity["revision"],
        receipts=[sha(p) for p in (args.capacity, args.graph) if p],
    )

    def launch(label, trace, selected):
        path = args.out / (label + ".json")
        save(args.out / "progress.json", dict(stage=label, **status))
        proc = multiprocessing.get_context("spawn").Process(
            target=child, args=(args, plan, identity, path, trace, selected)
        )
        proc.start()
        proc.join(2400)
        if proc.is_alive():
            proc.kill()
            proc.join()
            raise TimeoutError(label)
        require(proc.exitcode == 0 and path.is_file(), "Incomplete arm " + label)
        return read(path)

    reports = campaign(plan, launch)
    save(args.out / "summary.json", dict(**status, reports=reports, rollback=True))


if __name__ == "__main__":
    main()
