"""mini-cpu-v1. Reduced arithmetic and deterministic token tasks, never a Mini forward."""

from dataclasses import replace

import numpy as np

from scripts.mini_quality import SLICES, WIDTH, Pair, evaluate, seed_range
from vllm_cdna2.kernels.common.reference.numerics import bf16

FAULTS = ("split", "tile", "history", "stale")
VOCAB = 29


def fixture(section, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    context = list(map(int, rng.integers(1, VOCAB, size=73)))
    a, b = context[-2:]
    # Synthetic token tasks have an independent expected answer and an EOS (0).
    answers = {
        "prose": context[:5],
        "code": [a, b, b, a],
        "reasoning": [1 + (a + b) % 28],
        "retrieval": [context[17]],
        "edit": [context[3], b, context[5]],
        "warm": context[30:34],
    }
    return rng, context, (*answers[section], 0)


def generate(section, context, stale):
    history = context[:32]
    if stale:
        history[17] = history[17] % 28 + 1
    if section == "edit":
        history[4] = context[-1]
    history.extend(context[32:])
    a, b = history[-2:]
    target = {
        "prose": history[:5],
        "code": [a, b, b, a],
        "reasoning": [(a + b) % 28 + 1],
        "retrieval": history[17:18],
        "edit": history[3:6],
        "warm": history[30:34],
    }[section]

    def step(prefix):
        return target[len(prefix)] if len(prefix) < len(target) else 0

    output = []
    while len(output) < 8:
        output.append(step(output))
        if output[-1] == 0:
            break
    # Recorded proposal stub with a forced rejection, never used for inference.
    draft = [target[0], VOCAB - 1 if step(target[:1]) != VOCAB - 1 else 1, 2, 3, 4, 5, 6]
    state = []
    for token in draft:
        actual = step(state)
        if actual != token:
            if stale:
                state.append(token)
            state.append(actual)
            break
        state.append(token)
    while state[-1] and len(state) < 8:
        state.append(step(state))
    return tuple(output), tuple(state)


def reader(x, v, split):
    peak = np.maximum.accumulate([row.max() for row in x])
    if split:
        peak = np.max(x, axis=1)
    weight = np.exp(x - peak[:, None])
    factor = np.exp(peak - x.max())
    rounded = np.array([bf16(float(w)) for w in weight.flat], np.float32).reshape(weight.shape)
    return ((rounded * v).sum(axis=1) @ factor) / (weight.sum(axis=1) @ factor)


def make_pair(section, seed, fault=None):
    if fault is not None and fault not in FAULTS:
        raise ValueError(fault)
    rng, context, expected = fixture(section, seed)
    base = rng.standard_normal((WIDTH, VOCAB), dtype=np.float32)
    chosen = rng.integers(0, VOCAB, size=WIDTH)
    x = rng.standard_normal((2, 16), dtype=np.float32)
    x[0, 0] = 5
    v = rng.standard_normal(x.shape, dtype=np.float32)
    # Same operand repeat for clean controls. One future key lies outside
    # the current 31-key prefix, including at a query-tile boundary.
    future = x[1, -1]
    x[1, -1] = -np.inf
    ref = reader(x, v, False)
    signal = np.zeros(WIDTH, np.float32)
    signal[1] = reader(x, v, False) - ref
    stage = None
    if fault == "split":
        signal[1] = reader(x, v, True) - ref
        stage = "L0/local-max BF16"
    if fault == "tile":
        # Wrong row origin at the 16-row boundary admits a future key.
        x[1, -1] = future
        signal[16] = reader(x, v, False) - ref
        stage = "L0/query mask"
    if fault == "history":
        history = base[:5, 0].copy()
        old = history[-4:].copy()
        history[-1] = history[-2]
        signal[5] = (history[-4:] - old) @ np.array([0.125, 0.25, 0.5, 1], np.float32)
        stage = "L5/lag-1"
    if fault == "stale":
        signal[0] = 1
        stage = "refill/owner"
    # Fixed diagnostic readout amplifies split drift. No estimated model gaps.
    candidate = base.copy()
    candidate[np.arange(WIDTH), chosen] += signal * (4096 if fault == "split" else 1)
    original, _ = generate(section, context, False)
    generated, recovered = generate(section, context, fault == "stale")
    return Pair(
        seed,
        base,
        candidate,
        chosen,
        expected,
        original,
        generated,
        recovered,
        stage,
        stale=fault == "stale",
        bad_mask=fault == "tile",
    )


def run(fault=None):
    def rows(section, control):
        for seed in seed_range(section, control):
            pair = make_pair(section, seed, None if control else fault)
            if control:
                # Independently regenerate the clean fixture, including recovery.
                repeat = make_pair(section, seed)
                pair = replace(
                    pair, candidate=repeat.candidate, generated=repeat.generated, recovered=repeat.recovered
                )
            yield pair

    return {s: evaluate(s, rows(s, True), rows(s, False)) for s in SLICES}
