"""Offline rehearsal only. No device driver import, server, HTTP or accelerator."""

import argparse
import math
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from cdna2 import dspark, dspark_observe, isolation, serve, spec_bench
from cdna2.mini_width import width as mini_width
from cdna2.io import append, digest, read, save
from cdna2.mini_frames import CALL, END, EOS, MODEL, TEXT
from cdna2.runtime import runtime
from scripts import dspark_pair as pair
from scripts.dspark_simulation import Simulation

FAULTS = ("ids", "warmup", "recovery", "dispatch", "missing", "fallback", "target", "short",
          "overlap", "scheduler", "truncated", "call", "hbm", "order", "repeat", "steps")


def synthetic():
    return {name: dict(input_ids=[i+1]*(i+3), max_tokens=16+i, eos=EOS, held_out=i == 3,
                       tool="clock" if i == 3 else None, tool_ids=[22], payload_ids=[23, 24])
            for i, name in enumerate(("a", "b", "c", "d"))}


def plan(root, mode, cases, n, repeats=1):
    return dict(mode=mode, source="synthetic", concurrency=n, checkpoint=str((root / "model").resolve()),
                mtp=str((root / "mtp").resolve()), cases=cases, repeats=repeats, vllm=runtime()["vllm"] + "+fake",
                build="synthetic")


class Fake:
    source = "synthetic"

    def __init__(self, fault=None):
        self.fault = fault
        self.sizes = mini_width()

    def drain(self):
        pass

    def proposal(self, n, count):
        if self.spec:
            for _ in range(count):
                phase = read(self.out / "draft-phase.json")
                mode = self.mode
                if self.fault == "fallback" and phase["phase"].startswith("measured"):
                    mode = "eager"
                append(self.out / "draft-calls.jsonl", dict(
                    **phase, seq=self.seq, requested_steps=7, execution=mode, width=n*8, padded=n*8, scheduled=[8]*n,
                    speculator="MiniDSparkSpeculator", num_reqs=n, query_width=8, draft_tokens=n*7,
                    is_prefilling=[False]*n, has_prefill=False, decode_graph_eligible=True))
                self.seq += 1

    @contextmanager
    def engine(self, cfg, out, index):
        arm = cfg["method"]
        self.out, self.mode, self.spec = out, cfg["mode"], arm == "dspark"
        self.seq = self.batch_no = self.requests = self.steps = self.accepts = 0
        self.graph = {}
        self.sizes = mini_width(cfg.get("width_arm"))
        (out / "logs").mkdir()
        log = out / "logs/server.log"
        log.touch()
        save(out / "server-command.json", serve.serve_command(cfg))
        if self.spec:
            save(out / "draft.json", {} if self.fault == "dispatch" else dspark.expected_dispatch(cfg.get("width_arm")))
            if (out / dspark_observe.MARKER).exists():
                self.simulation = Simulation(out, self.mode, cfg.get("width_arm"))
        worker = dict(method=arm, vllm=runtime()["vllm"] + "+fake", device_name="synthetic MI210", rank=0, rocr="0",
                      kv="bfloat16", visits=[1]*6+[3]*12+[1]*6, loop_passes=3, site_sha256="synthetic")
        save(out / "worker-0.json", worker)
        if self.fault != "hbm":
            append(out / "hbm.jsonl", dict(hbm_devices=[dict(bus="fake", used_bytes=10000)]))
        yield dict(method=arm, mode_requested=self.mode, engine=index, workers=[worker], prefix_cache=False)
        if self.mode == "decode-graph" and self.fault != "target":
            log.write_text("\n".join(f"| {w} | {w} | 0 | FULL | {v} |" for w, v in self.graph.items()),
                           encoding="utf8")
        if self.fault == "order" and index == 1:
            append(out.parent / "order.jsonl", dict(arm=arm, index=index, start="extra"))

    def recovery(self, out):
        def greedy(prompt, n=16):
            return dict(prompt_token_ids=prompt, token_ids=[7]*n, logprobs=[-0.2]*n)
        a, b = greedy([1]*65), greedy([2]*1025)
        checks = [isolation.compare_continuations(label, row, row) for label, row in
                  zip(("A-AB", "B-AB", "A-BA", "B-BA", "recovery"), (a, b, a, b, a), strict=True)]
        suffix = greedy(a["prompt_token_ids"] + [7]*7, 9)
        if self.fault == "recovery" and self.spec:
            suffix["token_ids"][0] += 1
        save(out / "isolation.json", dict(checks=checks, suffix=suffix))
        if self.spec:
            for group in ([a], [b], [a, b], [b, a], [a], [suffix]):
                self.simulation.visit([(r["prompt_token_ids"], r["token_ids"], len(r["token_ids"]), "length")
                                       for r in group])

    def snapshot(self, out, name, spec):
        lines = [f"vllm:request_{phase}_time_seconds_{kind} {self.requests}"
                 for phase in ("prefill", "decode") for kind in ("count", "sum")]
        if spec:
            stats = dict(steps=self.steps, proposed=self.steps*self.sizes.verify, verified=self.steps*self.sizes.verify, accepted=self.accepts)
            if self.fault == "steps":
                stats.update(steps=self.requests, proposed=self.requests*7, verified=self.requests*7)
            lines += [f"vllm:spec_decode_num_{key}_total {stats[k]}" for k, key in spec_bench.COUNTERS.items()]
            lines += [f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{position="{i}"}} '
                      f'{self.accepts if i == 0 else 0}' for i in range(self.sizes.draft)]
            if self.fault == "missing":
                lines.pop()
        text = "\n".join(lines)
        (out / f"{name}.prom").write_text(text, encoding="utf8")
        return spec_bench.metrics(text, spec)

    def batch(self, items):
        n = len(items)
        measured = self.batch_no >= 3
        # For the short-counter fault, keep the reported counters internally
        # consistent. Only the independently observed stream gives it away.
        zero = self.batch_no % 2 == 1 or self.fault == "steps"
        width = self.sizes.verify+1 if self.spec else 1
        batch, steps = [], []
        for i, item in enumerate(items):
            prompt = item["input_ids"]
            finish = "stop"
            if item.get("simulate_cap"):
                ids = [MODEL, TEXT] + [11] * (item["max_tokens"] - 2)
                finish = "length"
            elif item["tool"]:
                ids = [MODEL, *item["tool_ids"], CALL, *item["payload_ids"], END, EOS]
                if self.fault == "call":
                    ids[1] += 1
            else:
                ids = [MODEL, TEXT, *([11]*(len(prompt) % 6 + 1)), END, EOS]
                if self.fault == "repeat" and measured:
                    ids[-3] += 1
            if self.spec and not item["tool"] and (
                self.fault == "ids" or (not measured and self.fault == "warmup")
            ):
                ids[-3] += 1
            start = 100*i if self.fault == "overlap" else 0
            first = start + 0.3
            last = first + (len(ids)-1)*(0.05 if self.spec else 0.08)
            batch.append(dict(prompt_token_ids=prompt, output_token_ids=ids, start=start, first=first,
                              last=last, end=last+0.01, first_event_tokens=1, events=len(ids),
                              prompt_tokens=len(prompt), completion_tokens=len(ids), finish=finish,
                              done=self.fault != "truncated"))
            steps.append(math.ceil((len(ids)-1)/(1 if zero or not self.spec else 2)))
        if self.spec:
            self.simulation.visit([(r["prompt_token_ids"], r["output_token_ids"], item["max_tokens"], r["finish"])
                                   for r, item in zip(batch, items, strict=True)],
                                  stride=1 if zero else 2, fallback=self.fault == "fallback" and measured)
        for j in range(max(steps)):
            size = sum(k > j for k in steps)
            if measured:
                self.graph[size*width] = self.graph.get(size*width, 0) + 1
        self.requests += n
        self.steps += sum(steps)
        self.accepts += sum(r["completion_tokens"]-1 for r in batch) - sum(steps)
        self.batch_no += 1
        if n > 1 and self.fault != "scheduler":
            keys = {str(i): digest(item["input_ids"]) for i, item in enumerate(items)}
            append(self.out / "schedule.jsonl", dict(new=keys, starts={k: 0 for k in keys},
                   preempted=[], evictions=0, tokens={k: len(item["input_ids"]) for k, item in zip(keys, items)}))
            append(self.out / "schedule.jsonl", dict(new={}, starts={k: 12 for k in keys},
                   preempted=[], evictions=0, tokens={k: width for k in keys}))
        return batch[:-1] if self.fault == "short" and measured else batch


def rehearse(root, cases, *, n=1, fault=None, repeats=1):
    with (patch("subprocess.Popen", side_effect=AssertionError("No subprocess")),
          patch("socket.socket", side_effect=AssertionError("No network")),
          patch.object(serve, "serving", side_effect=AssertionError("No server"))):
        for mode in pair.MODES if n <= 2 else ("eager",):
            driver = Fake(fault if mode == "decode-graph" or n > 2 else None)
            pair.run(root / mode, plan(root, mode, cases, n, repeats), driver)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--inputs", type=Path)
    p.add_argument("--repeats", type=int, choices=(1, 3, 5), default=1)
    args = p.parse_args()
    args.output.mkdir(parents=True)
    for size in (1, 2, 4, 16):
        cases = read(args.inputs) if args.inputs else synthetic()
        rehearse(args.output / str(size), cases, n=size, repeats=args.repeats)
        print(f"Synthetic pairs passed at concurrency {size}", flush=True)
    for fault in FAULTS:
        target = args.output / "failures" / fault
        try:
            rehearse(target, synthetic(), n=2, fault=fault)
        except (ValueError, KeyError, FileNotFoundError) as exc:
            if (target / "decode-graph/result.json").exists():
                raise
            print(f"Suppressed {fault} ({exc})")
        else:
            raise ValueError(f"Failed to reject {fault}")
