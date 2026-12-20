"""Verifier component contracts. No device stack is imported by these checks."""

import ast
from collections import Counter
from types import SimpleNamespace

import pytest

from vllm_cdna2.models.inkling2_mini import linear_timing, verifier


def layout(ids):
    flat = [e for row in ids for e in row]
    owners = [-1] * len(flat)
    slots = [len(flat)] * (16 * len(flat))
    counts = Counter()
    for slot, e in enumerate(flat):
        block = flat.index(e)
        owners[block] = e
        slots[block * 16 + counts[e]] = slot
        counts[e] += 1
    return slots, owners, len(slots)


@pytest.mark.parametrize("tokens", (8, 16))
@pytest.mark.parametrize("pattern", verifier.PATTERNS)
def test_layout(tokens, pattern):
    ids = verifier.routes(tokens, pattern)
    assert ids == verifier.routes(tokens, pattern)
    assert ids != verifier.routes(tokens, pattern, seed=874)
    stats = verifier.audit(ids, *layout(ids))
    hist = stats["experts_by_rows"]
    assert len(hist) == 16 and sum(hist) == stats["active"]
    assert sum(count * n for n, count in enumerate(hist, 1)) == tokens * 8
    assert stats["padded_rows"] + stats["slots"] == stats["active"] * 16
    if pattern in ("reuse", "spread", "pair"):
        size = {"reuse": tokens, "spread": 1, "pair": 2}[pattern]
        assert hist[size - 1] == 8 * tokens // size


@pytest.mark.parametrize("error", ("leader", "duplicate", "order", "sentinel", "truncated", "wrong_end"))
def test_bad_layout(error):
    ids = verifier.routes(8, "pair")
    slots, owners, end = layout(ids)
    if error == "leader":
        owners[0] = -1
    elif error == "duplicate":
        owners[8] = ids[1][0]
    elif error == "order":
        slots[0], slots[1] = slots[1], slots[0]
    elif error == "sentinel":
        slots[2] = 0
    elif error == "truncated":
        slots.pop()
    else:
        end -= 1
    with pytest.raises(ValueError):
        verifier.audit(ids, slots, owners, end)


@pytest.mark.parametrize(
    "ids",
    [
        [],
        [[0] * 8],
        [list(range(8))] * 17,
        [[0, 1, 2, 3, 4, 5, 6, 128]],
        [[0, 1, 2, 3, 4, 5, 6, -1]],
        [[True, 1, 2, 3, 4, 5, 6, 7]],
    ],
)
def test_bad_route(ids):
    with pytest.raises(ValueError):
        verifier.histogram(ids)


def test_no_short_prefill_or_partial_dispatch():
    for size in (1, 2, 7, 9, 15, 17, 512):
        with pytest.raises(ValueError):
            verifier.routes(size, "pair")
    with pytest.raises(ValueError):
        verifier.routes(8, "unknown")


@pytest.mark.parametrize("width", (8, 16))
def test_capture_replay(width):
    # No PyTorch dependency. Exercise the real visit order, copy callbacks,
    # exclusion of graph padding and detection of missing writes.
    class Slot:
        def copy_(self, ids):
            self.rows = ids.rows

    class Buffer(list):
        shape = (48, width, 8)

        def tolist(self):
            return [slot.rows for slot in self]

    hooks = [SimpleNamespace(layer_id=i, capture_fn=None) for i in range(48)]
    layers = []
    for i in range(24):
        ids = [i] if i < 6 else [i, i + 12, i + 24] if i < 18 else [i + 24]
        experts = SimpleNamespace(ep_size=1)
        if i < 20:
            experts.w13_weight_amax = object()
        layers.append(
            SimpleNamespace(mlp=SimpleNamespace(routing_captures=[hooks[j] for j in ids], experts=experts))
        )
    buffer = Buffer(Slot() for _ in hooks)
    live = [i % 2 == 0 for i in range(width)]
    hooks[-1].capture_fn = print
    with pytest.raises(ValueError, match="unused"):
        with verifier.capture_routes(layers, buffer):
            pytest.fail("Overwrote existing callback")
    assert hooks[0].capture_fn is None and hooks[-1].capture_fn is print
    hooks[-1].capture_fn = None
    with verifier.capture_routes(layers, buffer) as collect:
        for i, hook in enumerate(hooks):
            rows = verifier.routes(width, "spread" if i == 18 else "reuse")
            rows[1] = [-1] * 8
            hook.capture_fn(SimpleNamespace(shape=(width, 8), rows=rows))
            hook.capture_fn(SimpleNamespace(shape=(512, 8), rows=None))
        records = collect(live)
        assert [r["visit"] for r in records] == list(range(48))
        assert all(r["tokens"] == width // 2 for r in records)
        assert [records[j]["loop_pass"] for j in (6, 18, 30)] == [0, 1, 2]
        assert records[18]["active"] == width * 4 and records[30]["active"] == 8
        assert records[18]["format"] == "nvfp4" and records[44]["format"] == "mxfp8"
        for invalid in (live[:-1], [False] * width, [1] * width, [True] * width):
            with pytest.raises(ValueError):
                collect(invalid)
        buffer[3].rows = [[-1] * 8] * width
        with pytest.raises(ValueError):
            collect(live)
    assert all(hook.capture_fn is None for hook in hooks)


def test_verifier_variants_preserve_the_dot_epilogue():
    from vllm_cdna2.catalog import DATA

    sources = [
        DATA.parent / "models/inkling2/backend/ops/cdna2.py",
        DATA.parent / "models/inkling2_mini/verifier_projections.py",
    ]
    functions = {
        f.name: ast.unparse(f)
        for path in sources
        for f in ast.parse(path.read_text(encoding="utf8")).body
        if isinstance(f, ast.FunctionDef)
    }
    for name in ("_grouped_mm", "_packed_mm", "_thin_mm"):
        body = functions[name]
        assert body.count("tl.dot(") == 1
        assert ("if narrow:" in body) == (name == "_thin_mm")
        assert ("repl =" in body) == (name == "_packed_mm")
        assert body.split("acc = tl.dot")[1] == functions["_grouped_mm"].split("acc = tl.dot")[1]


def test_linear_inventory():
    shapes = list(linear_timing.shapes())
    assert len(set(shapes)) == 11
    assert {(s, n, k) for s, n, k, fp32 in shapes if fp32} == {(0, 128, 2304), (1, 4608, 64), (3, 4608, 64)}
    for streams, n, k, _ in shapes:
        launches = list(linear_timing.launches(streams, n))
        assert len(launches) == len(set(launches)) == (9 if streams else 18)
        assert launches[0] == (64 if streams and n > 64 else 32, 4, not streams)
        assert all(not split or not streams and k in (2304, 3072) for _, _, split in launches)
