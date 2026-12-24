"""Run the device helpers' straight-line arithmetic with CPU arrays and independent scalar oracles."""

import ast
import importlib.util
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from vllm_cdna2.catalog import DATA
from vllm_cdna2.kernels.common.reference import numerics, reference


class Value(np.ndarray):
    def to(self, dtype, bitcast=False):
        return self.view(dtype) if bitcast else self.astype(dtype)


def values(x):
    return np.asarray(x).view(Value)


def load(path):
    spec = importlib.util.spec_from_file_location("test_ops", DATA.parent / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def ops(monkeypatch):
    # Triton defaults floating literals to FP32. NumPy defaults two literals to FP64.
    def where(mask, a, b):
        if isinstance(a, float) and isinstance(b, float):
            a, b = np.float32(a), np.float32(b)
        return values(np.where(mask, a, b))

    tl = NS(
        constexpr=int,
        int32=np.int32,
        float32=np.float32,
        float64=np.float64,
        where=where,
        floor=np.floor,
        abs=np.abs,
        full=lambda *args: values(np.full(*args)),
        maximum=np.maximum,
        minimum=np.minimum,
        div_rn=np.divide,
        max=np.max,
        reshape=np.reshape,
        static_range=range,
        split=lambda x: (x[..., 0], x[..., 1]),
        store=lambda dest, value: stores.append((dest, float(value))),
    )
    stores = []
    monkeypatch.setitem(sys.modules, "vllm.triton_utils", NS(tl=tl, triton=NS(jit=lambda fn: fn)))
    common = load("kernels/common/inkling.py")
    common.stores = stores
    monkeypatch.setitem(sys.modules, "vllm_cdna2.kernels.common.inkling", common)
    return common


def test_all_encoded_values(ops):
    for width, kernel, oracle in ((16, ops._e2m1, reference.e2m1), (256, ops._e4m3, reference.e4m3fn)):
        actual = kernel(values(np.arange(width, dtype=np.int32))).astype(np.float32)
        expected = np.array([oracle(code) for code in range(width)], dtype=np.float32)
        finite = np.isfinite(expected)
        np.testing.assert_array_equal(actual[finite].view(np.uint32), expected[finite].view(np.uint32))
        np.testing.assert_array_equal(np.isnan(actual), ~finite)


def test_rounding_boundaries(ops):
    for grid, kernel in ((reference.E2M1, ops._round_e2m1), (numerics.E4M3, ops._round_e4m3)):
        midpoints = np.asarray([(a + b) / 2 for a, b in zip(grid, grid[1:])], dtype=np.float32)
        magnitudes = np.r_[0.0, np.nextafter(midpoints, 0), midpoints, np.nextafter(midpoints, np.inf)]
        x = values(np.r_[magnitudes, -magnitudes].astype(np.float32))
        expected = np.array([numerics.nearest(float(v), grid) for v in x], dtype=np.float32)
        np.testing.assert_array_equal(kernel(x).view(np.uint32), expected.view(np.uint32))


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
def test_shared_row_matches_oracle(ops, fmt):
    rng = np.random.default_rng(139)
    ties = [0.0, -0.0, 0.25, -0.75, 1.25, -1.75, 2.5, -3.5, 5.0, -6.0, 448.0, 0.0009765625]
    for row in [[0.0] * 128, (ties * 11)[:128], *rng.normal(size=(8, 128))]:
        x = values(np.array([numerics.bf16(float(v)) for v in row], dtype=np.float32))
        expected, _ = numerics.activation(x.tolist(), fmt)
        ops.stores.clear()
        with np.errstate(divide="ignore"):
            result = ops._quantize_finite(x, 10, 3, 128, fmt == "nvfp4")
        actual = np.asarray(result).reshape(-1)
        np.testing.assert_array_equal(
            actual.view(np.uint32), np.asarray(expected, dtype=np.float32).view(np.uint32)
        )
        if fmt == "nvfp4":
            assert ops.stores == [(13, max(abs(x)))]
        else:
            assert not ops.stores


def test_common_gate_table(ops):
    raw = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).float()
    actual = ops.activation_table("cpu")
    expected = torch.stack((4 * (raw / 4).tanh() * raw.sigmoid(), 25 * (raw / 25).tanh()))
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize("variant", [None, "A", "B", "activation", "bad-table", "unsupported"])
def test_backend_delegates_only_eligible_fusion(ops, variant):
    # Exercise the real forward without importing vLLM or allocating a full expert bank.
    mini = load("models/inkling2_mini/fusion_ops.py")
    x = torch.zeros((1, 2304), dtype=torch.bfloat16)
    pairs = torch.ones((8, 2304), dtype=torch.bfloat16)
    table = torch.zeros((2, 65536))
    maxima = torch.ones(8)
    events = []

    def project(a, weight, *args, prepared=None):
        events.append(weight)
        if weight == "w13":
            assert prepared is None and a is x
            return pairs
        assert prepared is (maxima if variant == "A" else None)
        return torch.ones_like(pairs)

    def record(name, output):
        def call(*_):
            events.append(name)
            return output

        return call

    mini.activate = record("activation", pairs)
    mini.prepare = record("prepare", (pairs, maxima))
    mini.combine = record("combine", torch.full_like(x, 8))
    layer = NS(
        gate=NS(topk=8, weight=torch.zeros(8), bias=torch.zeros(8), route_scale=1),
        routing_captures=[NS(capture_fn=None)],
        expert_map=None,
        experts=NS(
            w13_weight="w13",
            w13_weight_scale=None,
            w2_weight="w2",
            w2_weight_scale=None,
            gate_cap=4,
            up_cap=25,
            ep_size=1,
        ),
    )
    if variant:
        layer.expert_fusion = mini.MiniFusion(
            "A" if variant in ("bad-table", "unsupported") else variant,
            table[:1] if variant == "bad-table" else table,
        )
        layer.expert_fusion.supports = lambda *_: variant != "unsupported"
    tree = ast.parse((DATA.parent / "models/inkling2/backend/moe.py").read_text(encoding="utf8"))
    cls = next(node for node in tree.body if getattr(node, "name", None) == "Cdna2MoE")
    tree.body = [fn for fn in cls.body if getattr(fn, "name", None) == "forward"]
    scope = dict(
        torch=torch,
        envs=NS(VLLM_MOE_SKIP_PADDING=False),
        cdna2=NS(project=project),
        moe_align_block_size=lambda *a, **kw: None,
        linear_k_groups=lambda *_: torch.zeros(1, 8),
    )
    exec(compile(tree, "moe.py", "exec"), scope)
    result = scope["forward"](layer, x)
    assert torch.equal(result, torch.full_like(x, 8))
    assert events == {
        "A": ["w13", "prepare", "w2"],
        "B": ["w13", "w2", "combine"],
        "activation": ["w13", "activation", "w2"],
    }.get(variant, ["w13", "w2"])
