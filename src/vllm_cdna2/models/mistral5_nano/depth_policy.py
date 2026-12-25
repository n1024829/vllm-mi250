"""Opt-in depth selection between isolated single-request engine launches."""

import math
from dataclasses import dataclass
from statistics import median

from vllm_cdna2.models.mistral5_nano.nano_full import require
from vllm_cdna2.models.mistral5_nano.step_cost import committed_progress


@dataclass(frozen=True)
class Evidence:
    """Completed nonterminal windows with costs from uninstrumented matched trials."""

    steps: int
    seconds: float
    reached: tuple[int, ...]
    accepted: tuple[int, ...]

    def __post_init__(self):
        require(
            type(self.steps) is int
            and self.steps > 0
            and type(self.seconds) in (float, int)
            and math.isfinite(self.seconds)
            and self.seconds > 0,
            "Invalid measured cost",
        )
        limit = self.steps
        require(len(self.reached) == len(self.accepted) <= 2, "Invalid depth")
        for a, r in zip(self.accepted, self.reached, strict=True):
            require(type(a) is int and type(r) is int and 0 <= a <= r <= limit, "Invalid reached prefix")
            limit = a

    @property
    def expected_rate(self):
        # As in M2.36, update only at reached positions. No synthetic completions
        # are credited to requests stopped before the end of a draft window.
        survival = expected = 1.0
        for a, r in zip(self.accepted, self.reached, strict=True):
            survival *= (a + 1) / (r + 2)
            expected += survival
        return expected * self.steps / self.seconds


def select(orders, *, remaining):
    """Choose one depth before launch. Require a gain in every calibration order."""
    require(type(remaining) is int and remaining > 0, "Invalid token budget")
    if len(orders) < 2 or remaining == 1:
        return 0
    gains = {0: 1.0}
    for order in orders:
        require(
            0 in order and all(type(d) is int and d == len(e.reached) for d, e in order.items()),
            "Missing or mismatched target control",
        )
    for d in range(1, min(3, remaining)):
        if all(d in order and all(order[d].reached) for order in orders):
            gains[d] = min(order[d].expected_rate / order[0].expected_rate for order in orders)
    return max(gains, key=gains.get)


def calibration(progress, decode_tps):
    """Infer mean seconds per verification from matched steady-state committed rate."""
    require(math.isfinite(decode_tps) and decode_tps > 0, "Invalid throughput")
    require(progress["committed"] == progress["steps"] + sum(progress["accepted"]), "Inconsistent commits")
    return Evidence(
        progress["steps"],
        progress["committed"] / decode_tps,
        tuple(progress["reached"]),
        tuple(progress["accepted"]),
    )


def matched_order(arms, names=("english", "code")):
    """Pool equal workloads using elapsed decode time, excluding held-out prompts."""
    require(names and len(set(names)) == len(names), "Invalid calibration set")
    result = {}
    lengths = {}
    for depth, (trials, traces) in arms.items():
        samples = []
        for name in names:
            rows = trials[name]
            require(len(rows) >= 3, "Missing repetitions")
            n = lengths.setdefault(name, rows[0]["length"])
            require(n >= 4 and all(row["length"] == n for row in rows), "Mismatched output lengths")
            rates = [row["decode_tps"] for row in rows]
            require(all(math.isfinite(rate) and rate > 0 for rate in rates), "Invalid trial")
            progress = committed_progress(traces[name], depth, n)
            require(1 <= n - 1 - progress["committed"] <= depth + 1, "Invalid terminal window")
            sample = calibration(progress, median(rates))
            require(len(sample.reached) == depth, "Wrong trace depth")
            samples.append(sample)
        result[depth] = Evidence(
            sum(s.steps for s in samples),
            sum(s.seconds for s in samples),
            tuple(sum(s.reached[i] for s in samples) for i in range(depth)),
            tuple(sum(s.accepted[i] for s in samples) for i in range(depth)),
        )
    return result
