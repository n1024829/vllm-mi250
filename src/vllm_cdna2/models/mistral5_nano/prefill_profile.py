"""Attribute one separate 4,088-token request after the clean performance trials."""

import math
from contextlib import ExitStack
from functools import wraps
from unittest.mock import patch

from vllm_cdna2.models.mistral5_nano.nano_full import require


def summarize(chunks):
    require([c["rows"] for c in chunks] == [512] * 7 + [504], "Unexpected profile chunks")
    totals = {}
    for chunk in chunks:
        spans = chunk["spans"]
        for name, count in (
            ("target", 1),
            ("gdp", 32),
            ("attention", 8),
            ("conv", 32),
            ("rms", 32),
            ("recurrence", 32),
        ):
            require(len(spans[name]) == count, f"Missing {name} events")
        for name in ("routed", "ffn"):
            require(spans[name], f"Missing {name} events")
        for name, values in spans.items():
            require(all(math.isfinite(v) and v >= 0 for v in values), "Invalid device interval")
            totals[name] = totals.get(name, 0.0) + sum(values)
    require(totals["target"] > 0, "No prefill time")
    return totals


def measure(torch, ordered, generate):
    """Stream intervals include host submission gaps. Nested intervals overlap their parents."""
    from vllm_cdna2.models.mistral5_nano import model, prefill

    chunks = []
    active = None

    def wrap(original, label):
        @wraps(original)
        def instrument(*args, **kwargs):
            nonlocal active
            if label == "target":
                rows = len(args[1])
                if rows <= 1:
                    return original(*args, **kwargs)
                active = {}
                chunks.append((rows, active))
            if active is None:
                return original(*args, **kwargs)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            active.setdefault(label, []).append((start, end))
            start.record()
            try:
                return original(*args, **kwargs)
            finally:
                end.record()
                if label == "target":
                    active = None

        return instrument

    with ExitStack() as scope:
        for obj, key, name in [
            *((model, n, n) for n in ("target", "gdp", "attention", "ffn", "routed")),
            (prefill, "recurrent_chunk", "recurrence"),
            (ordered, "_mix", "conv"),
            (ordered, "_readout", "rms"),
            (ordered, "attend", "sparse"),
        ]:
            scope.enter_context(patch.object(obj, key, wrap(getattr(obj, key), name)))
        result = generate()
    torch.cuda.synchronize()
    samples = [
        dict(rows=rows, spans={name: [a.elapsed_time(b) for a, b in pairs] for name, pairs in events.items()})
        for rows, events in chunks
    ]
    return result, dict(chunks=samples, inclusive_ms=summarize(samples))
