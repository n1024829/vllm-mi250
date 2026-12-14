"""Synthetic, fixed-512 Mini prefill study. No serving, device or timing calls."""

import argparse
from collections import Counter
from itertools import groupby
import json
from pathlib import Path
import random
import sys

from cdna2.models import MINI, models
from cdna2.numerics import visits

INPUTS = (255, 256, 511, 512, 513, 1024, 3840)
PATTERNS = ("uniform", "skewed", "dispersed", "odd")
FALLBACK = ("padded", "mixed", "batched", "speculative", "graph", "microbatch", "missing", "unsupported")
FORMATS = ("nvfp4", "mxfp8")
SEED = 20261213


def visit_counts():
    mini = models()[MINI]
    config = mini["config"]["text_config"]
    # Mini's reviewed contiguous layer split, as required by cdna2.report.
    counts = {g["compute"]: g["tensors"] for g in mini["quant_groups"] if g["compute"] in FORMATS}
    if (counts != {"nvfp4": 40, "mxfp8": 8} or config["n_routed_experts"] != 128
            or config["num_experts_per_tok"] != 8 or config["num_hidden_layers"] != 24):
        raise ValueError("unexpected Mini shape")
    return Counter("nvfp4" if layer < 20 else "mxfp8" for layer, _ in visits(config))


def chunks(tokens, kind="solo"):
    if type(tokens) is not int or not 0 < tokens <= 4096 or kind not in ("solo", *FALLBACK):
        raise ValueError("invalid Mini scenario")
    layers = sum(visit_counts().values())
    for offset in range(0, tokens, 512):
        n = min(512, tokens - offset)
        paired = kind == "solo" and 256 <= n <= 512
        reason = "eligible" if paired else kind if kind != "solo" else "under-256"
        yield dict(offset=offset, tokens=n, reason=reason, planner=layers if paired else 0,
                   paired=2 * layers if paired else 0, grouped=0 if paired else 2 * layers,
                   quantize=2 * layers)


def routes(n, pattern, seed=SEED):
    """Assign eight distinct experts per token, flattened in routed-slot order."""
    if type(n) is not int or not 1 <= n <= 512 or pattern not in PATTERNS:
        raise ValueError("invalid route fixture")
    rng = random.Random(seed)
    if pattern == "uniform":
        return [e for _ in range(n) for e in rng.sample(range(128), 8)]
    if pattern == "skewed":
        return [e for _ in range(n) for e in rng.sample(range(16), 4) + rng.sample(range(16, 128), 4)]
    bank = rng.sample(range(128), 128)
    if pattern == "dispersed":
        return [bank[i % 128] for i in range(n * 8)]
    # Eight groups get at most 16 tokens each. The rest share the balance.
    # At 512 this makes 64 one-tile experts and 64 three-tile experts.
    cold = min(n // 16, 16) * 8
    groups = [i % 8 for i in range(cold)] + [8 + i % 8 for i in range(n - cold)]
    rng.shuffle(groups)
    return [e for g in groups for e in bank[g * 8:g * 8 + 8]]


def aligned(ids):
    buckets = [[] for _ in range(128)]
    rows = len(ids)
    if not rows or rows % 8 or rows > 4096:
        raise ValueError("invalid route size")
    for r, expert in enumerate(ids):
        if type(expert) is not int or not 0 <= expert < 128:
            raise ValueError("invalid expert")
        buckets[expert].append(r)
    owners, slots = [], []
    for expert, bucket in enumerate(buckets):
        owners.extend([expert] * ((len(bucket) + 15) // 16))
        slots.extend(bucket + [rows] * (-len(bucket) % 16))
    live = len(owners)
    bound = min(rows, 128)
    grid = bound + (rows - bound) // 16
    # Mimic stale allocated storage with plausible expert and output row.
    return slots + [0] * (16 * (grid - live)), owners + [owners[-1]] * (grid - live), live


def plan(owners, live):
    if not 0 < live <= len(owners) <= 512:
        raise ValueError("invalid live span")
    widths = [0] * len(owners)
    start = 0
    for _, group in groupby(owners[:live]):
        end = start + sum(1 for _ in group)
        for leader in range(start, end, 2):
            widths[leader] = min(2, end - leader)
        start = end
    return widths


def audit(ids, layout, widths, repeats=(8, 1)):
    """Check ownership, scatter uniqueness and W13/W2 gather sources."""
    slots, owners, live = layout
    if len(widths) != len(owners) or len(slots) != len(owners) * 16:
        raise ValueError("wrong allocation")
    seen = bytearray(len(ids))
    for i, width in enumerate(widths):
        if type(width) is not int or width not in (0, 1, 2):
            raise ValueError("invalid width")
        if not width:
            continue
        if i + width > live or owners[i] != owners[i + width - 1]:
            raise ValueError("cross-expert or stale leader")
        for r in slots[i * 16:(i + width) * 16]:
            if r == len(ids):
                continue
            if not 0 <= r < len(ids) or seen[r] or ids[r] != owners[i]:
                raise ValueError("duplicate or wrong expert")
            if (r // repeats[0], r // repeats[1]) != (r // 8, r):
                raise ValueError("wrong projection source")
            seen[r] = 1
    if not all(seen):
        raise ValueError("lost routed row")
    if widths != plan(owners, live):
        raise ValueError("wrong leaders")


def cost(layout, widths, paired):
    """One synthetic visit. Count whole packed weight and scale fragments."""
    _, owners, live = layout
    pairs = widths.count(2) if paired else 0
    active = live - pairs
    # Both projections use 72 column tiles. One pair shares packed fragments
    # at every K step of the independent W13 and W2 projections.
    stats = {}
    for fmt, bk, pack, scale in (("nvfp4", 128, 2, 16), ("mxfp8", 64, 1, 32)):
        steps = (2304 + 1152) // bk
        size = 32 * (bk // pack + bk // scale)
        saved = pairs * 72 * steps * size
        stats[fmt] = dict(control_fragments=live * 72 * steps, candidate_fragments=active * 72 * steps,
                          saved_bytes=saved, planner_limit_us_at_1TBps=saved / 1e6 if paired else None)
    return dict(grid=len(owners), live_tiles=live, pairs=pairs, singles=live - 2 * pairs,
                control_active=live * 72, control_inactive=(len(owners) - live) * 72,
                candidate_active=active * 72, candidate_inactive=(len(owners) - active) * 72,
                width_bytes=4 * len(owners) if paired else 0, formats=stats)


def guard_witness():
    """A conflicting metadata negative control for the experimental dispatch."""
    from types import SimpleNamespace as NS
    from scripts.prefill_stage import GUARD

    namespace = {}
    exec(compile(GUARD, "<prefill guard>", "exec"), namespace)

    def select(entries):
        ctx = NS(cudagraph_runtime_mode=NS(name="NONE"), attn_metadata=dict(enumerate(entries)))
        return namespace["_solo_prefill"](ctx, 512)

    def attention(live):
        return NS(max_query_len=live, num_actual_tokens=live,
                  query_start_loc=NS(shape=(2,)), seq_lens=NS(shape=(1,)))

    valid, padded = attention(512), attention(511)
    observed = [select([valid, padded]), select([padded, valid])]
    # Derive the expected result directly from live row counts, independently
    # of the generated guard under test.
    reference = all(md.num_actual_tokens == 512 for md in (valid, padded))
    return dict(observed=observed, require_all=reference, disagreement=observed != [reference] * 2)


def study(seed=SEED):
    """One fresh layout per chunk and pattern, held fixed over 48 layer visits."""
    counts = visit_counts()
    prompts = []
    for tokens in INPUTS:
        steps = list(chunks(tokens))
        for step in steps:
            step["routes"] = {}
            for pattern in PATTERNS:
                ids = routes(step["tokens"], pattern, seed + step["offset"])
                layout = aligned(ids)
                widths = plan(*layout[1:])
                audit(ids, layout, widths)
                step["routes"][pattern] = cost(layout, widths, bool(step["planner"]))
        totals = {}
        for pattern in PATTERNS:
            totals[pattern] = {key: sum(step["routes"][pattern]["formats"][fmt][key] * count
                                        for step in steps for fmt, count in counts.items())
                               for key in ("control_fragments", "candidate_fragments", "saved_bytes")}
        prompts.append(dict(tokens=tokens, chunks=steps, estimated=totals))
    return dict(synthetic=True, device_execution=False, budget=512, seed=seed, visits=counts, conflicting_metadata=guard_witness(),
                fallback={case: list(chunks(512, case)) for case in FALLBACK}, prompts=prompts)


def interpret(builds, seed):
    """Optional CPU-only cross-check using the generated planner and paired math."""
    import os
    from unittest.mock import patch

    if not __debug__ or os.environ.get("TRITON_INTERPRET") != "1":
        raise ValueError("require TRITON_INTERPRET=1 with assertions enabled")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import numpy as np
    import prefill_interpret as native

    sites = native.verify(builds)
    ns = native.kernels(builds, "pair")
    layouts, words = 0, 0
    rng = np.random.default_rng(seed)
    for n in (256, 511, 512):
        for pattern in PATTERNS:
            ids = routes(n, pattern, seed)
            slots, owners, live = aligned(ids)
            widths = plan(owners, live)
            array = np.array(ids, np.int32).reshape(n, 8)
            route = native.aligned(array)
            assert (slots, owners, 16 * live) == (route[0].tolist(), route[1].tolist(), route[2][0])
            actual = native.plan(ns["_pair_plan"], route)
            native.audit(array, route, actual)
            assert actual.tolist() == widths
            layouts += 1
            if n != 512:
                continue
            with patch.object(native.ti.InterpreterBuilder, "cast_impl", native.cast), \
                    patch.object(native.ti.InterpreterBuilder, "create_dot", native.dot):
                for nv in (True, False):
                    for repeat in (8, 1):
                        words += fragment(native, ns, rng, array, route, actual, nv, repeat)
    return dict(sites=sites, layouts=layouts, synthetic_bf16_words=words)


def fragment(native, ns, rng, ids, route, widths, nv, repeat):
    """One K fragment and 32 columns per expert, all 4096 routed slots."""
    import numpy as np

    k = 128 if nv else 64
    raw = rng.integers(0, 256 if nv else 64, (128, 32, 64), dtype=np.uint8)
    scales = rng.integers(48 if nv else 126, 58 if nv else 129, (128, 32, 8 if nv else 2), dtype=np.uint8)
    peaks = np.full(128, 1536, np.float32)
    den = np.ones(1, np.float32)
    x = rng.standard_normal((ids.size // repeat, k), dtype=np.float32)
    act = x.astype(np.float16) if nv else native.bf(x)
    maxima = rng.uniform(0.5, 1.5, len(x)).astype(np.float32)
    ref = native.reference(ids, act.astype(np.float32) if nv else native.unpack(act), maxima,
                           (raw, scales, peaks, den), nv, repeat)
    out = np.full((ids.size + 1, 32), 0x7fff, np.uint16)
    buf = native.buf
    ns["_paired_mm"][(len(widths), 1)](
        buf(widths), buf(act, not nv), buf(raw), buf(scales), buf(maxima), buf(peaks), buf(den),
        *map(buf, route), buf(out, True), ids.size, K=k, N=32, REPEAT=repeat, NV=nv,
        BM=16, BN=32, BK=k, LOADER=2)
    np.testing.assert_array_equal(out[:-1], ref)
    assert np.all(out[-1] == 0x7fff) and not np.any((ref & 0x7f80) == 0x7f80)
    return int(ref.size)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", type=int, default=SEED)
    cli.add_argument("--interpret", type=Path, metavar="BUILDS")
    args = cli.parse_args()
    result = study(args.seed)
    if args.interpret:
        result["interpreter"] = interpret(args.interpret, args.seed)
    print(json.dumps(result, indent=2))
