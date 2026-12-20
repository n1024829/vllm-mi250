"""Deterministic routed layers with independent scalar packing and accumulation."""
import math

from .models import model_shape, models
from .numerics import activation, bf16, f32, route
from .reference import decode, matmul, pack

PATTERNS = ("reuse", "spread", "skew")


def schedules(shape, count, pattern):
    """A bank of 2*topk global experts crosses the middle EP boundary."""
    width, top = shape["experts"], shape["topk"]
    if count < 1 or pattern not in PATTERNS or width < 2 * top:
        raise ValueError("Invalid route pattern or shape")
    first = width // 2 - top
    for token in range(count):
        if pattern == "reuse":
            slots = list(range(top))
        elif pattern == "skew":
            slots = list(range(top - 1)) + [top - 1 + token % (top + 1)]
        else:
            slots = [(i + token * top) % (2 * top) for i in range(top)]
        if token % 2:
            slots.reverse()
        yield [first + slot for slot in slots]


def routing(model, count, pattern):
    item = models()[model]
    cfg = item["config"].get("text_config", item["config"])
    shape = model_shape(item)
    ergo = bool(shape["shared_intermediate"])
    factor = cfg["moe_routed_scaling_factor" if ergo else "route_scale"]
    logits, ids, weights = [], [], []
    for wanted in schedules(shape, count, pattern):
        scores = [-12.] * shape["experts"]
        for slot, idx in enumerate(wanted):
            scores[idx] = 2. - slot / 2
        picked, gamma = route(scores, [0.] * len(scores), shape["topk"], factor, ergo=ergo)
        if picked != wanted:
            raise ValueError("Unexpected fixture routing")
        logits.append(scores)
        ids.append(picked)
        weights.append(list(map(bf16 if ergo else f32, gamma)))
    bank = sorted({i for row in ids for i in row})
    return {"bank": bank, "ids": ids, "local": [[bank.index(i) for i in row] for row in ids],
            "weights": weights, "logits": logits}


def inputs(count, width):
    return [[((i * 5 + t * 3) % 17 - 8) / 8 for i in range(width)] for t in range(count)]


def layout(fmt, n, k, expert):
    """Each row selects a signed channel. Scales and columns depend on expert identity."""
    if fmt not in {"nvfp4", "mxfp4", "mxfp8"} or k % 32 or min(k, n) <= 0:
        raise ValueError("Invalid packed fixture dimensions")
    block = 16 if fmt == "nvfp4" else 32
    raw, scales = bytearray(), bytearray()
    for r in range(n):
        col = (7 * r + 3 * expert) % k
        sign = (r + expert) % 3 == 0
        codes = [0] * k
        codes[col] = (184 if sign else 56) if fmt == "mxfp8" else (10 if sign else 2)
        raw.extend(codes if fmt == "mxfp8" else pack(codes))
        for b in range(k // block):
            exponent = (r + b + expert) % 3 - 1
            scales.append(56 + 8 * exponent if fmt == "nvfp4" else 127 + exponent)
    return bytes(raw), bytes(scales)


def _project(x, matrix, fmt, ergo):
    a, mul = (x, 1.) if ergo else activation(x, fmt)
    return [bf16(f32(v * mul)) for v in matmul([a], matrix)[0]]


def sparse_project(x, n, idx, fmt, ergo):
    """Full-width analytic equivalent of the one-nonzero-per-row packed fixture."""
    a, mul = (x, 1.) if ergo else activation(x, fmt)
    group = 16 if fmt == "nvfp4" else 32
    out = []
    for r in range(n):
        col = (7 * r + 3 * idx) % len(x)
        sign = -1 if (r + idx) % 3 == 0 else 1
        scale = 2. ** ((r + col // group + idx) % 3 - 1)
        out.append(bf16(f32(a[col] * sign * scale * mul)))
    return out


def _norm(x, scale, eps):
    rms = math.sqrt(math.fsum(v * v for v in x) / len(x) + eps)
    return [bf16(v / rms * scale) for v in x]


def _inkling(pairs, gamma, cfg):
    def cap(x, c):
        return c * math.tanh(x / c) if c else x
    return [bf16(cap(g, cfg["mlp_gate_softcap"]) * (1 / (1 + math.exp(-g)))
                 * cap(u, cfg["mlp_up_softcap"]) * gamma)
            for g, u in zip(pairs[::2], pairs[1::2], strict=True)]


def _relu2(values):
    return [bf16(max(0., x) ** 2) for x in values]


def reference(model, fmt, *, count=2, pattern="spread", width=64, detailed=False):
    """Decode packed narrow matrices or evaluate full-width sparse rows analytically."""
    item = models()[model]
    cfg = item["config"].get("text_config", item["config"])
    shape = model_shape(item)
    ergo = bool(shape["shared_intermediate"])
    if fmt not in ({"mxfp4"} if ergo else {"nvfp4", "mxfp8"}):
        raise ValueError("Incompatible activation recipe")
    routes = routing(model, count, pattern)
    hidden, mid = (shape["hidden"], shape["intermediate"]) if width is None else (width, width)
    data = inputs(count, hidden)
    stages = {k: [] for k in ("up", "activation", "down", "combine")}
    if ergo:
        stages.update(norm=[], shared=[], weighted=[], routed=[])
    matrices = {}
    for idx in routes["bank"] if width is not None else ():
        matrices[idx] = []
        for n in (width if ergo else 2 * width, width):
            packed, scales = layout(fmt, n, width, idx)
            matrices[idx].append(decode(packed, scales, n=n, k=width, fmt=fmt))
    for x, chosen, weights in zip(data, routes["ids"], routes["weights"], strict=True):
        combined = [[] for _ in x]
        for idx, weight in zip(chosen, weights, strict=True):
            if width is None:
                pairs = sparse_project(x, mid if ergo else 2 * mid, idx, fmt, ergo)
            else:
                pairs = _project(x, matrices[idx][0], fmt, ergo)
            act = _relu2(pairs) if ergo else _inkling(pairs, weight, cfg)
            result = (sparse_project(act, hidden, idx, fmt, ergo) if width is None
                      else _project(act, matrices[idx][1], fmt, ergo))
            stages["up"].extend(pairs)
            stages["activation"].extend(act)
            stages["down"].extend(result)
            if ergo:
                result = _norm(result, 1 + idx % 4 / 8, cfg["rms_norm_eps"])
                stages["norm"].extend(result)
            if ergo:
                stages["weighted"].extend(f32(v * weight) for v in result)
            for dst, v in zip(combined, result, strict=True):
                dst.append(v * weight if ergo else v)
        merged = [bf16(math.fsum(col)) for col in combined]
        if ergo:
            stages["routed"].extend(merged)
            # Identity and negative identity BF16 matrices exercise a distinct shared branch.
            shared = _norm([-v for v in _relu2(x)], .75, cfg["rms_norm_eps"])
            stages["shared"].extend(shared)
            merged = [bf16(x + y) for x, y in zip(merged, shared, strict=True)]
        stages["combine"].extend(merged)
    if ergo and not detailed:
        del stages["weighted"], stages["routed"]
    return stages


def full_matrix():
    """Emit one portable regression digest for every planned full-width CPU fixture."""
    from .io import digest
    from .plan import make_queue

    for job in make_queue({"gpu_ids": [0], "scope": "full"}):
        if job["kind"] != "experts":
            continue
        for count, pattern in job["cases"]:
            observed = reference(job["model"], job["format"], count=count, pattern=pattern, width=None)
            if len(observed["combine"]) != count * job["shape"]["hidden"] or len(set(observed["combine"])) < 2:
                raise ValueError("Degenerate expert result")
            yield {"model": job["model"], "format": job["format"], "tokens": count,
                   "pattern": pattern, "stages": list(observed), "sha256": digest(observed)}
            del observed


if __name__ == "__main__":
    from .io import canonical
    for row in full_matrix():
        print(canonical(row), flush=True)
