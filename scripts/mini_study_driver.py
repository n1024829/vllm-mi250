"""Shared study protocol. The rehearsal supplies a local substitute for the server."""
from collections import Counter
import math
import re

from cdna2 import isolation, serve, spec_bench
from cdna2.io import append, digest, save
from scripts import dspark_pair, mini_dspark_bench as bench
from scripts.dspark_pair import require
from scripts.mini_study import INPUTS


def recovery(out, long):
    if not long:
        spec_bench.probes(out)
        spec_bench.checked_recovery(out)
        return
    # The historical 65+1025 batch can exceed the 256K multi-request
    # scratch budget. Exercise both orders within the 168-row ceiling.
    a, b = isolation.inputs(*isolation.seeds(serve.prompt_tokens), (65, 65))["AB"]
    x, = serve.greedy_batch([a])
    y, = serve.greedy_batch([b])
    ab = serve.greedy_batch([a, b])
    ba = serve.greedy_batch([b, a])
    again, = serve.greedy_batch([a])
    suffix, = serve.greedy_batch([a+x["token_ids"][:7]], max_tokens=9)
    checks = [isolation.compare_continuations(*args) for args in (
        ("A-AB", x, ab[0]), ("B-AB", y, ab[1]), ("A-BA", x, ba[1]),
        ("B-BA", y, ba[0]), ("recovery", x, again))]
    save(out/"isolation.json", dict(checks=checks, suffix=suffix))
    require(all(row["verdict"] == "pass" for row in checks)
            and suffix["token_ids"] == x["token_ids"][7:], "Long recovery failed")


def replay_counts(log, batches, *, probe=False):
    # Stock graph_counts groups by raw size only. A padded 8 -> 16
    # dispatch cannot stand in for an eight-row FULL replay.
    counts = Counter()
    for width, count in re.findall(
            r"\|\s*(\d+)\s*\|\s*\1\s*\|\s*0\s*\|\s*(?:CUDAGraphMode\.)?FULL\s*\|\s*(\d+)\s*\|", log):
        counts[width] += int(count)
    # Scheduled Mini uses an eight-row draft even for five-row target queries.
    # Its actual draft replay is checked separately in the worker trace.
    live = Counter(w for b in batches for w in b.get("live_targets", b["draft_widths"]))
    if probe:
        require(set(live) == {8, 16, 24, 32}, "Incomplete shrinking draft replay")
    targets = Counter(w for b in batches for w in b["target_widths"])
    require(live and not (live-targets) and all(counts.get(str(w), 0) >= n for w, n in targets.items()),
            "Missing target FULL replay")
    return counts


def check_scores(reference, candidate):
    """Compare identical prefixes. Keep all positions for inspection and gate answer spans."""
    require(reference.keys() == candidate.keys() and len(reference) == 15, "Incomplete safety set")
    deltas = []
    for name, ref in reference.items():
        row = candidate[name]
        require(row["start"] == ref["start"] and row["prompt"] == ref["prompt"], "Different score input")
        for i, (a, b) in enumerate(zip(ref["scores"], row["scores"], strict=True), 1):
            require(math.isfinite(a) and math.isfinite(b) and max(a, b) <= 0, "Invalid score")
            if i >= ref["start"]:
                require(ref["top"][i-1] == row["top"][i-1], "Changed answer choice: "+name)
                deltas.append(abs(a-b))
    require(len(deltas) == 39 and sum(len(r["scores"]) for r in candidate.values()) == 230,
            "Incomplete answer spans")
    require(max(deltas) < .10, "Answer score drift requires review")
    return max(deltas)


def check_retrieval(rows, align):
    require([r["label"] for r in rows] == ["amber", "cobalt", "jade", "amber"], "Missing retrieval")
    expected = [0, 262144, 262144, 262144+511//align*align]
    require([r["hits"] for r in rows] == expected and all(r["passed"] for r in rows),
            "Long retrieval or prefix failure")
    for r in rows:
        require(r["tokens"] == len(r["scores"]) > 0 and all(math.isfinite(s) and s <= 0 for s in r["scores"])
                and math.isfinite(r["ttft"]) and r["ttft"] > 0, "Missing long scores or TTFT")
    require(rows[0]["output"] == rows[-1]["output"] and
            max(abs(a-b) for a, b in zip(rows[0]["scores"], rows[-1]["scores"], strict=True)) < .10,
            "Cold and reused retrieval differ")


class Protocol:
    def __init__(self, inputs, plans):
        require(digest(inputs) == INPUTS, "Changed private inputs")
        self.inputs, self.plans = inputs, plans
        self.reference = self.long_reference = None
        self.index = 0

    def start(self, config, long, directory):
        self.long, self.directory, self.config = long, directory, config
        self.settings = self.plans["long" if long else "short"][config]
        self.index = 0
        if config.endswith("/ordinary"):
            directory.mkdir()
            save(directory/"ordinary.json", self.settings)
        else:
            bench.initialize(directory, self.settings)
        self.open()
        self.admit()
        if not config.endswith("/ordinary"):
            # Enforce all four graph shapes outside application timings. The cap
            # spacing lets a verification batch drain even at high acceptance.
            probe = bench.drain_probe(self.settings["sampler"] == "probabilistic")
            mark = self.offset()
            proof = self.measure(probe, 121700, hits=0 if long else None, probe=True)
            counts = replay_counts(self.graph_log(mark), [proof], probe=True)
            save(directory/"shrink.json", dict(widths=proof["draft_widths"], target=counts))

    def measure(self, items, seed, *, hits=None, probe=False):
        index = self.index
        self.index += 1
        tag = f"measured-{index}"
        before = self.snapshot(tag+"-before")
        result = bench.measure(self.directory, index, items, seed, hits=hits, probe=probe)
        after = self.snapshot(tag+"-after")
        counters = dspark_pair.delta(before, after, len(items), True)
        require(counters["steps"]+counters["accepted"] >= sum(r["tokens"]-1 for r in result["requests"]),
                "Insufficient verifier counters")
        result["counters"] = counters
        return result

    def safety(self, path):
        scores = self.scores()
        save(path/"scores.json", scores)
        matches = [[t == a for t, a in zip(row["top"][row["start"]-1:],
                    self.inputs["fixed"][name]["ids"][row["start"]:], strict=True)]
                   for name, row in scores.items()]
        spans = sum(all(m) for m in matches)
        correct = sum(sum(m) for m in matches)
        require(spans >= 10 and correct >= 34, "Below fixed-prefix reference")
        if self.config == "bf16/ordinary":
            self.reference = scores
        gap = check_scores(self.reference, scores)
        return dict(cases=15, positions=230, answers=39, spans=spans, correct=correct, max_answer_gap=gap)

    def shared(self, path):
        history, turns = self.inputs["history"], self.inputs["turns"]
        # Change the first token so this small smoke cannot prime the cold fill.
        short = [(history[0]+1) % 199998] + history[1:16384]
        smoke = []
        offset = self.offset()
        for expected, indices in ((0, [11]), (16384, [12, 13, 14, 15])):
            items = [dict(input_ids=short+turns[i], max_tokens=256) for i in indices]
            smoke.append(self.measure(items, 121700, hits=expected))
        replay_counts(self.graph_log(offset), smoke)
        save(path/"short-reuse.json", smoke)
        retrieval = self.retrieve()
        save(path/"retrieval.json", retrieval)
        check_retrieval(retrieval, 32 if self.settings["target"] == "bf16" else 64)
        if self.settings["target"] == "bf16":
            self.long_reference = retrieval
        else:
            for a, b in zip(self.long_reference, retrieval, strict=True):
                require(a["output"] == b["output"] and
                        max(abs(x-y) for x, y in zip(a["scores"], b["scores"], strict=True)) < .10,
                        "Long retrieval differs from BF16")
        offset = self.offset()
        extra = self.measure([dict(input_ids=history+turns[0], max_tokens=256)], 121700, hits=262144)
        extra["full_graph_counts"] = replay_counts(self.graph_log(offset), [extra])
        if self.settings.get("diagnostic_only"):
            # Preserve this completed phase if a subsequent branch fails.
            save(path/"warm-512.private.json", extra)
        return dict(cold_ttft_s=retrieval[0]["ttft"], capacity=self.capacity, warm_512=extra)

    def run(self, stage, seeds, path):
        if stage == "safety":
            return self.safety(path)
        result = self.shared(path) if self.long else {}
        offset = self.offset()
        batches = []
        cases = self.inputs["cases"]
        groups = {digest(cases[key]["input_ids"]): i for i, group in enumerate(bench.GROUPS) for key in group}
        for rep, seed in enumerate(seeds):
            if self.long:
                first = 1+5*rep
                prompts = [dict(input_ids=self.inputs["history"]+suffix, max_tokens=256)
                           for suffix in self.inputs["turns"][first:first+5]]
                cohorts = (prompts[:1], prompts[1:])
            else:
                cohorts = bench.cohorts(cases, finalist=stage == "finalist")
            for items in cohorts:
                batch = self.measure(items, seed, hits=262144 if self.long else None)
                batch["group"] = rep if self.long else groups[batch["requests"][0]["prompt"]]
                batches.append(batch)
                append(path/"batches.jsonl", batch)
        counts = replay_counts(self.graph_log(offset), batches)
        result.update(batches=batches, full_graph_counts=counts, peak_hbm_bytes=self.peak())
        return result
