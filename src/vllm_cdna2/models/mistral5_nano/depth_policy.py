"""Opt-in depth selection between isolated single-request engine launches."""

import math
from dataclasses import dataclass

from vllm_cdna2.models.mistral5_nano.nano_full import require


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
