"""Offline and component-only experiments for Mini's TP1 DSpark verifier."""

from collections import Counter
from contextlib import contextmanager
from random import Random

from vllm_cdna2.catalog import MINI, models
from vllm_cdna2.kernels.common.reference.numerics import visits

PATTERNS = ("spread", "pair", "reuse", "skew", "uniform")
SEED = 20261215
PLANNED = ("plan", "thin", "thin64")


def expert_arms(nv):
    return ("control", "plan", "thin") + (("thin64", "packed_w13", "packed_w2") if nv else ())


def routes(tokens, pattern, seed=SEED):
    if tokens not in (8, 16) or pattern not in PATTERNS:
        raise ValueError("Expected a full verifier shape and known routing pattern")
    rng = Random(seed)
    bank = rng.sample(range(128), 128)
    rows = []
    for i in range(tokens):
        if pattern == "uniform":
            row = rng.sample(bank, 8)
        elif pattern == "skew":
            row = bank[:3] + rng.sample(bank[3:], 5)
        else:
            start = 8 * {"spread": i, "pair": i // 2, "reuse": 0}[pattern]
            row = bank[start : start + 8]
        rng.shuffle(row)
        rows.append(row)
    return rows


def histogram(ids):
    """Count live assignments only. Filter graph padding before calling this."""
    if not 1 <= len(ids) <= 16:
        raise ValueError("Invalid number of live rows")
    by_expert = Counter()
    for row in ids:
        if len(row) != 8 or any(type(e) is not int or not 0 <= e < 128 for e in row) or len(set(row)) != 8:
            raise ValueError("Invalid top-eight route")
        by_expert.update(row)
    hist = Counter(by_expert.values())
    return dict(
        tokens=len(ids),
        active=len(by_expert),
        slots=8 * len(ids),
        padded_rows=16 * len(by_expert) - 8 * len(ids),
        experts_by_rows=[hist[i] for i in range(1, 17)],
    )


@contextmanager
def capture_routes(layers, buffer, *, both=False):
    """Keep the diagnostic buffer alive with its graphs.

    Install before capture. Clear to -1 before each observed replay and collect
    outside the graph, before another target call can overwrite these slots.
    """
    config = models()[MINI]["config"]["text_config"]
    schedule = visits(config)
    if len(layers) != config["num_hidden_layers"] or tuple(buffer.shape) not in (
        (len(schedule), 8, 8),
        (len(schedule), 16, 8),
    ):
        raise ValueError("Expected Mini layers and a fixed-width visit buffer")
    width = buffer.shape[1]
    hooks, formats = [], []
    for index, (layer, step) in enumerate(schedule):
        moe = layers[layer].mlp
        hook = moe.routing_captures[step]
        if hook.layer_id != index or hook.capture_fn is not None or moe.experts.ep_size != 1:
            raise ValueError("Expected unused TP1 Mini routing captures in visit order")
        hooks.append(hook)
        formats.append("nvfp4" if hasattr(moe.experts, "w13_weight_amax") else "mxfp8")

    def observe(ids, index):
        # Shapes are static during capture. No device scalar reads here.
        if both and width == 16 and tuple(ids.shape) == (8, 8):
            buffer[index, :8].copy_(ids)
        elif tuple(ids.shape) == (width, 8):
            buffer[index].copy_(ids)

    def collect(live):
        n = len(live)
        if (
            n != width
            and not (both and width == 16 and n == 8)
            or any(type(item) is not bool for item in live)
            or not any(live)
        ):
            raise ValueError("Expected a nonempty scheduler mask for this replay")
        result = []
        for index, ((layer, step), rows) in enumerate(zip(schedule, buffer.tolist(), strict=True)):
            actual = [row for row, keep in zip(rows[:n], live, strict=True) if keep]
            result.append(
                dict(
                    visit=index,
                    layer=layer,
                    loop_pass=step,
                    format=formats[index],
                    width=n,
                    **histogram(actual),
                )
            )
        return result

    try:
        for index, hook in enumerate(hooks):
            hook.capture_fn = lambda ids, i=index: observe(ids, i)
        yield collect
    finally:
        for hook in hooks:
            hook.capture_fn = None


def audit(ids, slots, owners, padded):
    """Prove unique writes, exact slot order, safe padding and sparse ownership."""
    stats = histogram(ids)
    flat = [item for row in ids for item in row]
    r = len(flat)
    if r not in (64, 128) or len(slots) != 16 * r or padded != 16 * r or len(owners) != r:
        raise ValueError("Unexpected plan size")
    for b, expert in enumerate(flat):
        if b != flat.index(expert):
            if owners[b] != -1:
                raise ValueError("Duplicate owner")
            continue
        expected = [i for i, e in enumerate(flat) if e == expert]
        tile = slots[16 * b : 16 * b + 16]
        if owners[b] != expert or tile != expected + [r] * (16 - len(expected)):
            raise ValueError("Wrong leader, slot order or sentinel")
    return stats


def kernels():
    from vllm_cdna2.models.inkling2.backend.ops.cdna2 import _grouped_mm

    from .verifier_ops import _verify_plan
    from .verifier_projections import _packed_mm, _thin_mm

    return dict(_grouped_mm=_grouped_mm, _thin_mm=_thin_mm, _packed_mm=_packed_mm, _verify_plan=_verify_plan)
