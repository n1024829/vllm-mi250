"""Deterministic branch and deadline fixtures for the Mini controller."""
from contextlib import nullcontext

from cdna2.io import digest, save, save_rows
from scripts.dspark_pair import require
from scripts.mini_study import BASE, MIXED, RESERVE, Study, audit

PROB = "bf16/probabilistic"


def sample(stage, seeds, latency=1., rate=1., *, ttft=.1, cap=False):
    batches = []
    for rep, seed in enumerate(seeds):
        long = stage == "long"
        for group in ([rep] if long else range(3 if stage == "finalist" else 2)):
            for i in ([0, 4] if long else range(5)):
                n = 1 if i < 4 else 4
                requests = [dict(prompt=digest([group, j if n == 4 else i]), tokens=256 if long else 17,
                    finish="length" if long or cap else "stop", elapsed=latency,
                    ttft=ttft, decode_tps=1/latency) for j in range(n)]
                counters = dict(steps=32*n if long else 2*n, **{f"pos{j}": n for j in range(7)})
                batches.append(dict(clients=n, group=group, seed=seed, requests=requests, counters=counters,
                                    aggregate_tps=rate, expected_hits=262144 if long else None))
    return batches


class Scenario:
    synthetic = True
    active = None
    now = 0

    def __init__(self, name):
        self.name, self.order = name, []

    def limit(self, deadline):
        self.deadline = deadline
        return nullcontext()

    def close(self):
        self.active = None

    def start(self, config, long, path):
        require(self.active is None, "More than one active server")
        self.active = config

    def run(self, stage, seeds, path):
        config, name = self.active, self.name
        self.order.append((stage, config))
        if name == "timeout":
            self.now = self.deadline
        if ((name == "reference" and config == "bf16/ordinary")
                or (name == "unsafe" and config == "int8/ordinary")
                or (name == "packed" and config == MIXED)
                or (name == "withdraw" and config == PROB and stage == "finalist")
                or (name == "long-fail" and config.startswith("int8/") and stage == "long")
                or (name == "retry-fail" and stage == "reverse")
                or (name == "sampler-fail" and config == PROB)):
            raise ValueError("Injected evidence failure")
        if stage == "safety":
            return dict(positions=230)
        latency, rate, ttft, cap = 1., 1., .1, False
        if config == MIXED and name in ("split", "retry-fail", "second", "reversal"):
            latency, rate = (.80, .90) if stage != "reverse" or name != "reversal" else (1.20, 1.10)
        if name == "second" and config == "int8/probabilistic":
            latency, rate = 1.1, 1.3
        if name in ("withdraw", "guard", "capped", "bf16-split") and config == PROB:
            latency, rate = .8, .9 if name == "bf16-split" else 1.15
            ttft = .106 if name == "guard" else .1
            cap = name == "capped"
        if name == "mixed-win" and config.startswith("int8/"):
            latency, rate = .9, 1.15
        batches = sample(stage, seeds, latency, rate, ttft=ttft, cap=cap)
        save_rows(path/"batches.jsonl", batches)
        return dict(batches=batches, peak_hbm_bytes=12345, capacity=262912, cold_ttft_s=1.)


def exercise(out, *, mixed):
    expected = {"guard": BASE, "capped": BASE, "withdraw": BASE, "sampler-fail": BASE,
                "deadline": None, "timeout": None}
    if mixed:
        expected.update({"reference": None, "unsafe": BASE, "packed": BASE, "split": MIXED,
                         "second": MIXED, "reversal": BASE, "retry-fail": BASE, "long-fail": BASE,
                         "mixed-win": MIXED})
    else:
        expected["bf16-split"] = PROB
    out.mkdir()
    checks = {}
    for name, winner in expected.items():
        driver = Scenario(name)
        root = out/name
        study = Study(driver, root, mixed=mixed, end=RESERVE+1 if name == "deadline" else 60000,
                      clock=lambda: driver.now)
        try:
            report = study.run()
        except (ValueError, TimeoutError):
            if winner is not None:
                raise
            report = audit(root)
        require(driver.active is None, "Missing cleanup")
        if winner is None:
            state = {"deadline":"refused", "timeout":"timeout", "reference":"failed"}[name]
            require(report["status"] == "stopped" and report["attempts"][0]["status"] == state
                    and len(report["attempts"]) == 1, "Failure was not contained")
        else:
            require(report["short"]["config"] == winner, "Unexpected short selection in "+name)
            require(report["long"]["winner"] == ("int8" if name == "mixed-win" else "bf16"),
                    "Unexpected long selection")
        if name in ("unsafe", "packed"):
            require(not any(stage=="long" and arm.startswith("int8/") for stage, arm in driver.order),
                    "Unsafe cache reached long study")
        if name in ("split", "second", "bf16-split", "reversal"):
            order = [arm for stage, arm in driver.order if stage == "reverse"]
            require(order == [MIXED if mixed else PROB, BASE] and
                    report["short_requests"] == (128 if mixed else 112), "Wrong repeat budget or order")
        if name == "second":
            require(report["decisions"][-1]["reason"] == "repeat-spent", "Second dispute repeated")
        if name == "withdraw":
            require([arm for stage,arm in driver.order if stage == "finalist"] == [PROB, BASE],
                    "Withdrawn finalist was not replaced")
        checks[name] = dict(outcome=report["status"], short=winner, attempts=len(driver.order))
    save(out/"checks.json", dict(synthetic=True, checks=checks))
    return checks
