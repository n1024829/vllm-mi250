"""Untimed C1/C4 graph writer parity on an allocated gfx90a die."""

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from vllm_cdna2.io import digest, read, sha
from vllm_cdna2.models.mistral5_nano import fusion, performance, run_4k
from vllm_cdna2.models.mistral5_nano import nano_full as nf
from vllm_cdna2.models.mistral5_nano import qualification as q
from vllm_cdna2.models.mistral5_nano import qualification_worker as worker

NAMES = ("english", "code", "french", "maths")


class Trace:
    """Retain graph outputs and live indices, never synchronise inside capture."""

    def __init__(self, torch, target, engine):
        self.torch = torch
        self.engine = engine
        self.tick = torch.zeros(1, dtype=torch.int32, device=target.lm_head.weight.device)
        self.hidden = []
        self.routes = []
        self.state = []
        self.records = []
        self.add_request = engine.add_request
        self.has_unfinished_requests = engine.has_unfinished_requests

    def observe(self, prefix, kind, streams, routes, cache, meta):
        if prefix == "layers.0.":
            self.hidden.clear()
            self.routes.clear()
            self.state.clear()
            # This increment must execute afresh for every replay.
            self.tick.add_(1)
        self.hidden.append(streams.clone())
        if routes is not None:
            self.routes.append(routes.clone())
        if kind != "-":
            # Pointers are stable for the lifetime of this capture.
            self.state.append((kind, cache, meta))

    def attach(self, model):
        forward = model.target

        def traced(bank, x, lookup, reduce, **kwargs):
            # Only the graph body receives packed recurrent index tensors.
            if not isinstance(lookup(0)[1], self.torch.Tensor):
                return forward(bank, x, lookup, reduce, **kwargs)
            nf.require(bank.observer is None, "Concurrent observer")
            bank.observer = self.observe
            try:
                return forward(bank, x, lookup, reduce, **kwargs)
            finally:
                bank.observer = None

        return patch.object(model, "target", traced)

    def fingerprint(self, tensors):
        result = sha256()
        for t in tensors:
            result.update(t.detach().contiguous().view(self.torch.uint8).cpu().numpy().tobytes())
        return result.hexdigest()

    def active(self):
        for kind, pool, meta in self.state:
            if kind == "M":
                for t in pool:
                    yield t.index_select(0, meta)
            else:
                page, offset = meta.slots // pool.p, meta.slots % pool.p
                for t in (pool.keys, pool.scales, pool.kv):
                    yield t[page, offset]

    def step(self):
        result = self.engine.step()
        tick = self.tick.item()
        if tick != len(self.records):
            nf.require(tick == len(self.records) + 1, "Unexpected decode count")
            nf.require(
                (len(self.hidden), len(self.routes), len(self.state)) == (44, 28, 40),
                "Incomplete layer observations",
            )
            self.records.append(
                dict(
                    residual=self.fingerprint(self.hidden),
                    routes=self.fingerprint(self.routes),
                    state=self.fingerprint(self.active()),
                )
            )
        return result


def validate(record):
    nf.require(len(record["launch"]) == 32, "Missing launch ID")
    rows = record["rows"]
    nf.require(rows in (1, 4), "Expected C1 or C4")
    fused = record["writer"] != "off"
    if fused:
        nf.require(record["writer"] in fusion.WRITERS, "Unknown writer")
    expected = {str(i): 0 for i in range(1, rows + 1)}
    expected[str(rows)] = 13
    nf.require(record["body"] == record["head"] == expected, "Wrong replay counts")
    dispatch = {str(rows): dict(warmup=72, capture=72, replay=13 * 72)} if fused else {}
    nf.require(record["dispatch"] == dispatch, "Wrong writer counts")
    nf.require(
        len(record["steps"]) == 14
        and len(record["passes"]) == 2
        and all(len(v) == 64 for v in record["passes"]),
        "Missing trace",
    )
    for step in record["steps"]:
        nf.require(
            sorted(step) == ["residual", "routes", "state"] and all(len(v) == 64 for v in step.values()),
            "Missing layer evidence",
        )


def compare(records):
    writers = [record["writer"] for record in records]
    nf.require(
        len(writers) == 4 and writers[0] == writers[3] == "off" and writers[1] == writers[2] != "off",
        "Require control, fused, fused, control",
    )
    nf.require(len({record["launch"] for record in records}) == 4, "Repeated launch")
    for record in records:
        validate(record)
        for key in ("manifest", "wheel", "device", "rows", "steps", "passes"):
            nf.require(record[key] == records[0][key], f"Graph writer mismatch in {key}")
    return dict(rows=records[0]["rows"], order=writers, exact_steps=14)


def run(args):
    rows = args.rows
    fused = args.writer != "off"
    os.environ.update({k: v for k, v in run_4k.ENV.items() if k != "ROCR_VISIBLE_DEVICES"})
    os.environ.update(
        performance.flags("combined"),
        VLLM_CDNA2_NANO_C4=str(int(rows == 4)),
        VLLM_CDNA2_NANO_FUSION=f"c{rows}={args.writer}" if fused else "off",
        VLLM_CDNA2_NANO_GRAPH_WRITER=str(int(fused)),
    )
    run_4k.verify(args.kit, args.manifest)
    expected, _, identity = q.inputs(args.kit, args.model, verify=True)
    nf.require(identity["reference"] == performance.REFERENCE_SHA256, "Wrong extended oracle")
    q.check_mount(args.model)

    import torch
    from vllm import LLM
    from vllm.plugins import load_general_plugins

    from vllm_cdna2.models.mistral5_nano import model

    worker.check_environment(torch)
    load_general_plugins()
    settings = q.settings(args.model, 0)
    settings["max_num_seqs"] = 4 if rows == 4 else 2
    llm = LLM(**settings)
    (target,) = llm.apply_model(lambda m: m)
    graph = target.decode_graph
    nf.require(graph is not None and graph.max_rows == rows and target.prefill, "Wrong graph mode")
    nf.require(
        {n: w.name for n, w in graph.writers.items()} == ({rows: args.writer} if fused else {}),
        "Wrong policy",
    )
    trace = Trace(torch, target, llm.llm_engine)
    passes = []
    with trace.attach(model):
        for index, names in enumerate((NAMES[:rows], NAMES[:rows][::-1])):
            nf.require(nf.clear_state(llm.llm_engine, target) == 72, "Incomplete cache reset")
            prompts = {name: nf.CASES[name][1] for name in names}
            result = worker.simultaneous(trace, prompts, expected, f"batch{index}")
            nf.require(len(trace.records) == (index + 1) * 7, "Missing graph step")
            nf.require(
                graph.body_replays[rows] == graph.head_replays[rows] == (6, 13)[index], "Missing replay"
            )
            passes.append(digest(result))
    torch.cuda.synchronize()
    (wheel,) = args.kit.glob("*.whl")
    return dict(
        rows=rows,
        writer=args.writer,
        launch=uuid4().hex,
        manifest=args.manifest,
        wheel=sha(wheel),
        device=torch.cuda.get_device_name(0),
        passes=passes,
        steps=trace.records,
        body=graph.body_replays,
        head=graph.head_replays,
        dispatch=graph.writer_counts,
        peak_bytes=torch.cuda.max_memory_allocated(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    check = sub.add_parser("compare")
    check.add_argument("reports", type=Path, nargs=4)
    arm = sub.add_parser("run")
    arm.add_argument("model", type=Path)
    arm.add_argument("kit", type=Path)
    arm.add_argument("manifest")
    arm.add_argument("rows", type=int, choices=(1, 4))
    arm.add_argument("writer", choices=("off", *fusion.WRITERS))
    arm.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.action == "compare":
        nf.require(len({p.resolve() for p in args.reports}) == 4, "Repeated report")
        print(json.dumps(compare([read(p) for p in args.reports])))
        return
    nf.require(not args.output.exists(), "Use a fresh report")
    payload = json.dumps(run(args), allow_nan=False)
    validate(json.loads(payload))
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")


if __name__ == "__main__":
    main()
