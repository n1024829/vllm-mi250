"""Opt-in depth selection for isolated single-request engine launches."""

import math
import time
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


def admit(model, orders, *, remaining, env):
    """Configure one fresh isolated TP1 worker. Never resize a live recurrent cache."""
    from vllm_cdna2.models.mistral5_nano.qualification import settings

    require(
        env.get("VLLM_CDNA2_NANO_4K") == "1"
        and env.get("VLLM_ENABLE_V1_MULTIPROCESSING") == "0"
        and env.get("VLLM_CDNA2_NANO_EXPERT_TILE", "16") == "16"
        and all(
            env.get("VLLM_CDNA2_NANO_" + name, "0") == "0"
            for name in (
                "MTP_DIRECT",
                "GRAPH_512",
                "PREFILL_4K",
                "BATCH_READS",
                "CONV_SILU",
                "GATED_RMS",
                "EXPERT_REUSE",
                "MTP_CACHE_METADATA",
            )
        ),
        "Expected an isolated graph calibration profile",
    )
    depth = select(orders, remaining=remaining)
    options = settings(model, int(depth > 0))
    env.pop("VLLM_CDNA2_NANO_MTP_DEPTH", None)
    if depth:
        options["speculative_config"]["num_speculative_tokens"] = depth
        if depth == 2:
            env["VLLM_CDNA2_NANO_MTP_DEPTH"] = "2"
    env["VLLM_CDNA2_NANO_GRAPH_4K"] = str(int(depth == 0))
    env["VLLM_CDNA2_NANO_MTP_GRAPH"] = str(int(depth > 0))
    env["VLLM_CDNA2_NANO_MTP_BATCH_GDP"] = str(int(depth > 0))
    return depth, options


@dataclass
class BreakEven:
    """One-way depth-one fallback for an isolated, unpadded request.

    Consume only completed nonterminal verification steps. Target rate must
    represent the actual fallback path, including any remaining draft work.
    """

    target_tps: float
    minimum: int = 12

    def __post_init__(self):
        require(
            math.isfinite(self.target_tps)
            and self.target_tps > 0
            and type(self.minimum) is int
            and self.minimum >= 2,
            "Invalid fallback calibration",
        )
        self.reset()

    def reset(self):
        self.steps = 0
        self.committed = 0
        self.seconds = 0.0
        self.depth = 1

    def observe(self, committed, seconds):
        require(
            self.depth == 1
            and type(committed) is int
            and committed in (1, 2)
            and math.isfinite(seconds)
            and seconds > 0,
            "Invalid depth-one observation",
        )
        self.steps += 1
        self.committed += committed
        self.seconds += seconds
        if self.steps >= self.minimum and self.committed <= self.seconds * self.target_tps:
            self.depth = 0
        return self.depth


def adaptive_generate(engine, prompt, request_id, params, *, gate, cap=64):
    """Run one exclusive qualification request with stock dynamic depth scheduling.

    Only adjust the next proposal budget. In-flight proposals must still be
    verified by vLLM. Keep TTFT, terminal steps and empty polls out of the
    sample count, but charge intervening polls to the next delivered step.
    """
    from vllm_cdna2.models.mistral5_nano.nano_full import generate

    require(not engine.has_unfinished_requests(), "Fallback needs an idle engine")
    scheduler = engine.engine_core.engine_core.scheduler
    lookup = scheduler.dynamic_sd_lookup
    require(
        scheduler.num_spec_tokens == 1 and lookup is not None and lookup[1] == 1,
        "Expected dynamic depth one",
    )
    gate.reset()

    class Exclusive:
        add_request = engine.add_request
        has_unfinished_requests = engine.has_unfinished_requests
        previous = None
        delivered = 0

        def step(self):
            rows = engine.step()
            if not rows or not gate.depth:
                return rows
            (row,) = rows
            require(row.request_id == request_id, "Unexpected concurrent request")
            (output,) = row.outputs
            count = len(output.token_ids)
            if not row.finished and count > self.delivered:
                now = time.perf_counter()
                if self.previous is not None:
                    lookup[1] = gate.observe(count - self.delivered, now - self.previous)
                self.previous = now
                self.delivered = count
            return rows

    try:
        return generate(Exclusive(), prompt, request_id, params, cap=cap)
    finally:
        lookup[1] = 1
