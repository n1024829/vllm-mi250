"""Matched-prefix Mini verifier accounting. Synthetic fixtures, no inference or timing."""

import json
import math
import random
from collections import Counter, deque
from dataclasses import dataclass

from vllm_cdna2.models.inkling2.draft_cpu import accepted_prefix
from vllm_cdna2.models.inkling2_mini.mini_width import width

ARMS = ("seven", "trim4", "batch", "recent")
VOCAB = 201024
KV = 2 * 8 * 128 * 2


@dataclass(frozen=True)
class Trace:
    owner: int
    target: tuple
    chains: tuple
    stop: str


def fixture(seed, natural):
    """Toy IDs and seven-column acceptance fixtures indexed by every target offset."""
    rng = random.Random(seed)
    length = rng.randrange(73, 385) if natural else 512
    ids = tuple(rng.randrange(1, 128) for _ in range(length + 7))
    if natural:
        ids = ids[: length - 1] + (0,) + ids[length:]
    chains = []
    # Alternate easy and difficult spans. This is a verifier test vector,
    # not a proposal algorithm, model output or a fitted acceptance curve.
    for i in range(length):
        easy = (i // 48 + seed) % 2 == 0
        match = 0.93 if easy else 0.53
        chains.append(tuple(t if rng.random() < match else 129 for t in ids[i : i + 7]))
    return Trace(seed, ids[:length], tuple(chains), "eos" if natural else "length")


def verify(trace, i, k):
    draft = trace.chains[i]
    if len(draft) != 7 or k not in (4, 7):
        raise ValueError("Expected full original chain and supported width")
    remaining = trace.target[i : i + k + 1]
    # Invalid sentinel at the end is never committed. Stop or cap dominates.
    expected = remaining[:k] + (-1,) * max(0, k - len(remaining))
    accepted = accepted_prefix(draft[:k], expected, width=k)
    result = draft[:accepted] + remaining[accepted : accepted + 1]
    if not result or result != remaining[: len(result)]:
        raise ValueError("target parity")
    rejection = accepted + 1 if accepted < min(k, len(remaining)) else None
    return result, accepted, rejection


def choose(arm, active, streak):
    if arm in ("seven", "trim4"):
        return width(arm).verify
    if arm == "batch":
        return 4 if active >= 3 else 7
    if arm == "recent":
        return 4 if active >= 2 and streak >= 2 else 7
    raise ValueError(arm)


def walk(traces, clients, arm, context):
    """Synchronous decode waves with immediate slot refill and next-round budgets."""
    if clients not in (1, 2, 4) or not traces or len({t.owner for t in traces}) != len(traces):
        raise ValueError("Invalid owners or concurrency")
    queue = deque(traces)
    active = {}
    stats = Counter()
    histogram = Counter()
    streak = 0
    while queue or active:
        while queue and len(active) < clients:
            t = queue.popleft()
            active[t.owner] = (t, [], choose(arm, min(clients, len(active) + 1 + len(queue)), 0))
            streak = 0
        live = len(active)
        stats["waves"] += 1
        outcomes = []
        for owner, (trace, ids, k) in list(active.items()):
            result, a, reject = verify(trace, len(ids), k)
            stats["kv_read_bytes"] += (context + len(ids)) * KV
            stats["rounds"] += 1
            stats["draft"] += 7
            stats["accepted"] += a
            stats["emitted"] += len(result)
            stats["rows"] += k + 1
            stats["trimmed"] += 7 - k
            stats["waste"] += k + 1 - len(result)
            stats["recoveries"] += int(reject is not None)
            if reject:
                histogram[reject] += 1
            ids.extend(result)
            outcomes.append(a)
            if len(ids) == len(trace.target):
                stop = "eos" if ids[-1] == 0 else "length"
                if tuple(ids) != trace.target or stop != trace.stop or 0 in ids[:-1]:
                    raise ValueError("stop or token mismatch")
                stats[stop] += 1
                del active[owner]
        streak = streak + 1 if len(active) == live and max(outcomes) <= 2 else 0
        # Budget for surviving lanes comes from this wave, before refill.
        for owner, (trace, ids, _) in active.items():
            active[owner] = (trace, ids, choose(arm, live, streak))
    r = stats["rounds"]
    return dict(
        stats,
        accepted_per_round=stats["accepted"] / r,
        emitted_per_round=stats["emitted"] / r,
        rejection_positions=dict(sorted(histogram.items())),
        kv_write_bytes=stats["rows"] * KV,
        logical_logit_bytes=(stats["draft"] + stats["rows"]) * VOCAB * 4,
        peak_draft_logit_bytes=min(clients, len(traces)) * 7 * VOCAB * 4,
    )


def cost(stats, row_share, clients, *, pad=False, sampling=0.0):
    """Normalise a fully occupied seven-proposal wave to one before sampling."""
    if not 0 <= row_share <= 0.6 or sampling < 0:
        raise ValueError("Invalid cost")
    lanes = stats["rounds"] / clients
    rows = 8 * stats["rounds"] if pad else stats["rows"]
    return {
        "draft": 0.30 * lanes,
        "verification": (0.60 - row_share) * lanes + row_share * rows / (8 * clients),
        "launch": 0.10 * stats["waves"],
        "sampling": sampling * lanes,
    }


def compare(control, candidate, clients, share, pad=False, sampling=0.0):
    def per_token(x):
        return sum(cost(x, share, clients, pad=pad, sampling=sampling).values()) / x["emitted"]

    if any(control.get(k, 0) != candidate.get(k, 0) for k in ("emitted", "eos", "length")):
        raise ValueError("Unmatched outputs")
    return per_token(candidate) / per_token(control) - 1


def sample_step(target, proposal, rng):
    """Single categorical speculative draw with rejection and residual recovery."""
    if len(target) != len(proposal) or any(
        not math.isclose(sum(p), 1, abs_tol=1e-12) or any(x < 0 or not math.isfinite(x) for x in p)
        for p in (target, proposal)
    ):
        raise ValueError("Invalid distributions")
    indices = range(len(target))
    i = rng.choices(indices, proposal)[0]
    if rng.random() < min(1, target[i] / proposal[i]):
        return i, True
    return rng.choices(indices, [max(0, p - q) for p, q in zip(target, proposal, strict=True)])[0], False


def commit(slot, owner, prefix, proposal, accepted, correction):
    """Toy two-phase rollback oracle. Cancellation is represented by no correction."""
    if owner is None or slot != [owner, list(prefix)] or not 0 <= accepted <= len(proposal):
        raise ValueError("stale slot")
    slot[1].extend(proposal)
    del slot[1][len(prefix) + accepted :]
    if correction is None:
        slot[:] = [None, []]
    else:
        slot[1].append(correction)


def sampling_control(seed=281218, draws=40000):
    rng = random.Random(seed)
    observed = Counter()
    accepted = 0
    for _ in range(draws):
        value, ok = sample_step([0.1, 0.2, 0.7], [0.7, 0.2, 0.1], rng)
        observed[value] += 1
        accepted += ok
    return {"frequency": [observed[i] / draws for i in range(3)], "acceptance": accepted / draws}


def study(seed):
    for natural in (True, False):
        traces = [fixture(seed + i, natural) for i in range(16)]
        for clients in (1, 2, 4):
            for context in (3584, 262144):
                rows = {arm: walk(traces, clients, arm, context) for arm in ARMS}
                base = rows["seven"]
                for arm, stats in rows.items():
                    yield dict(
                        seed=seed,
                        context=context,
                        clients=clients,
                        arm=arm,
                        natural=natural,
                        stats=stats,
                        component_cost=cost(stats, 0.25, clients),
                        relative=[compare(base, stats, clients, s) for s in (0.1, 0.25, 0.5)],
                        padded=compare(base, stats, clients, 0.25, True),
                        sampled_cost=compare(base, stats, clients, 0.25, sampling=0.15),
                    )


if __name__ == "__main__":
    for seed in (181218, 281218):
        for row in study(seed):
            print(json.dumps(row, sort_keys=True))
