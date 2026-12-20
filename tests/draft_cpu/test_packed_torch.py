"""Compare the CPU adapters against scalar arithmetic and explicit slot gathers."""

import pytest
import torch

from vllm_cdna2 import hf_reference
from vllm_cdna2.kernels.common.nvfp4 import packed
from vllm_cdna2.kernels.common.reference.numerics import activation, bf16
from vllm_cdna2.kernels.common.reference.reference import decode
from vllm_cdna2.models.inkling2_mini import packed_probe


def route(ids, e, first=0):
    return tuple(torch.tensor(a, dtype=torch.int32) for a in packed.align(ids, first, e))


def fixture(fmt, repeat=3, k=128, n=7):
    p = packed.Projection(fmt, 4, n, k, repeat)
    gen = torch.Generator().manual_seed(238)
    ids = [0, 3, 1, 3, 3, 2, 1, 0, 1, -1, -1, -1]
    x = torch.randint(-4, 5, (len(ids) // repeat, k), generator=gen).bfloat16()
    w = torch.randint(256, p.weight_shape, generator=gen, dtype=torch.uint8)
    if fmt == "mxfp8":
        w = (w & 135) | 56
    s = torch.randint(-1, 2, p.scale_shape, generator=gen)
    s = (56 + s * 8 if fmt == "nvfp4" else 127 + s).byte()
    return p, x, w, s, ids


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8", "mxfp4"])
@pytest.mark.parametrize("repeat", [1, 3])
@pytest.mark.parametrize("k", [32, 96, 128])
def test_scalar_gather(fmt, repeat, k):
    p, x, w, s, ids = fixture(fmt, repeat, k)
    r = route(ids, p.experts)
    nv = fmt == "nvfp4"
    mx4 = fmt == "mxfp4"
    peaks = torch.tensor([0.5, 1.0, 2.0, 4.0]) if nv else None
    den = torch.tensor([2.0]) if nv else None
    if mx4:
        out = packed.ergo_project(x, w, s, r, repeat)
    else:
        if nv:
            typed_w, typed_s = w, s.view(torch.float8_e4m3fn)
        else:
            typed_w, typed_s = w.view(torch.float8_e4m3fn), s
        out = packed.inkling_project(x, typed_w, typed_s, peaks, den, r, len(ids), repeat)
    expected = torch.zeros_like(out)
    for i, expert in enumerate(ids):
        if expert < 0:
            continue
        weight = decode(w[expert].numpy().tobytes(), s[expert].numpy().tobytes(), n=p.n, k=k, fmt=fmt)
        a = x[i // repeat].tolist()
        vals, factor = (a, 1.0) if mx4 else activation(a, fmt)
        if nv:
            factor *= peaks[expert].item() / den.item()
        expected[i] = torch.tensor([bf16(sum(q * v for q, v in zip(row, vals)) * factor) for row in weight])
    assert torch.equal(expected, out)
    if repeat == 1 and not mx4:
        a, maximum = hf_reference.round_inputs(torch, x, nv)
        prepared = maximum.flatten() if nv else torch.full((len(x),), float("nan"))
        fused = packed.inkling_project(a, w, s, peaks, den, r, len(ids), repeat, prepared=prepared)
        assert torch.equal(fused, out)


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8", "mxfp4"])
def test_sharded_slots_and_stale_tail(fmt):
    p, x, w, s, _ = fixture(fmt, repeat=1, n=259)
    ids = [3, 3, 3, 0, 2, -1] * 17
    x = x[0].expand(len(ids), -1).contiguous()
    kw = {}
    if fmt == "nvfp4":
        x = x.half()
        kw = dict(row_max=torch.full((len(x),), 1536.0), weight_max=torch.ones(4), denominator=torch.ones(1))
    expected = packed.project(p, x, w, s, route(ids, 4), **kw)
    local = packed.Projection(fmt, 1, p.n, p.k, 1)
    actual = torch.zeros_like(expected)
    for rank in range(4):
        slots, owners, pad = route(ids, 1, rank)
        stale = (
            torch.cat((slots, torch.zeros(16, dtype=torch.int32))),
            torch.cat((owners, torch.zeros(1, dtype=torch.int32))),
            pad,
        )
        if kw:
            kw["weight_max"] = torch.ones(1)
        result = packed.project(local, x, w[rank : rank + 1], s[rank : rank + 1], stale, **kw)
        assert not result[torch.tensor(ids) != rank].count_nonzero()
        actual += result
    assert torch.equal(expected, actual)


def test_reject_bad_shapes_and_scales():
    p, x, w, s, ids = fixture("mxfp8")
    base = dict(p=p, x=x, weight=w, scales=s, routing=route(ids, 4))
    for wrong in (
        dict(x=x.float()),
        dict(x=x[:, :-1]),
        dict(weight=w[:3]),
        dict(weight=w.float()),
        dict(scales=s.transpose(1, 2)),
        dict(scales=s.view(torch.float8_e4m3fn)),
        dict(denominator=torch.ones(1)),
        dict(row_max=torch.ones(len(x))),
        dict(variant="packed"),
        dict(routing=tuple(i.long() for i in base["routing"])),
    ):
        with pytest.raises(ValueError):
            packed.project(**(base | wrong))
    with pytest.raises(ValueError):
        packed.inkling_project(x, w, s, torch.ones(4), None, base["routing"], len(ids), p.repeat)
    with pytest.raises(ValueError):
        packed.inkling_project(
            x, w, s, None, None, base["routing"], len(ids), p.repeat, prepared=torch.ones(len(x))
        )


@pytest.mark.parametrize("index,value", [(0, -1), (0, 13), (1, 4), (2, 15), (2, 160)])
def test_reject_bad_plan(index, value):
    p, x, w, s, ids = fixture("mxfp4")
    routing = route(ids, p.experts)
    routing[index][0] = value
    with pytest.raises(ValueError):
        packed.project(p, x, w, s, routing)


def test_duplicate_write():
    p, x, w, s, ids = fixture("mxfp4")
    routing = route(ids, p.experts)
    routing[0][1] = routing[0][0]
    with pytest.raises(ValueError, match="repeated"):
        packed.project(p, x, w, s, routing)


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
def test_reject_before_quantizing(monkeypatch, fmt):
    p, x, w, s, ids = fixture(fmt)
    monkeypatch.setattr(hf_reference, "round_inputs", lambda *_: pytest.fail("Unexpected launch"))
    kw = dict(
        x=x,
        weight=w,
        scales=s,
        rows=len(ids),
        repeat=p.repeat,
        routing=route(ids, p.experts),
        amax=torch.ones(4) if fmt == "nvfp4" else None,
        denominator=torch.ones(1) if fmt == "nvfp4" else None,
    )
    for change in (
        dict(x=None),
        dict(x=x.to("meta")),
        dict(weight=w[1]),
        dict(scales=None),
        dict(scales=s.to("meta")),
        dict(rows=11),
        dict(repeat="a"),
        dict(routing=()),
        dict(routing=(None, None, None)),
        dict(variant="other"),
        dict(denominator=torch.ones(2)),
    ):
        with pytest.raises(ValueError):
            packed.inkling_project(**(kw | change))


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8", "mxfp4"])
def test_empty_shard_and_zero_inputs(fmt):
    p, x, w, s, ids = fixture(fmt)
    x.zero_()
    for first in (0, 8):
        r = route(ids, p.experts, first)
        if fmt == "mxfp4":
            out = packed.ergo_project(x, w, s, r, p.repeat)
        else:
            outer = (torch.ones(4), torch.ones(1)) if fmt == "nvfp4" else (None, None)
            out = packed.inkling_project(x, w, s, *outer, r, len(ids), p.repeat)
        assert out.shape == (len(ids), p.n) and not out.count_nonzero()


@pytest.mark.parametrize(
    "model,fmt", [(packed_probe.MINI, "mxfp8"), (packed_probe.SMALL, "nvfp4"), (packed_probe.ERGO, "mxfp4")]
)
@pytest.mark.parametrize("down", [True, False])
def test_probe_on_narrow_banks(monkeypatch, model, fmt, down):
    monkeypatch.setattr(
        packed_probe, "model_shape", lambda _: dict(experts=128, topk=8, hidden=128, intermediate=64)
    )
    result = packed_probe.case(torch, model, fmt, down, "cpu")
    assert result["bank"][-1] == (15 if model == packed_probe.SMALL else 127)
    assert result["repeat"] == (1 if down else 8)
    assert result["checks"]["torch"] == dict(values=16 * result["n"], different=0)


def test_probe_reports_error_coordinates():
    expected = torch.zeros(4, 5, dtype=torch.bfloat16)
    actual = expected.clone()
    actual[2, 4] = float("nan")
    result = packed_probe.compare(expected, actual)
    assert result["different"] == 1 and result["first"]["slot"] == 2 and result["first"]["column"] == 4
    with pytest.raises(ValueError):
        packed_probe.compare(expected, actual.float())
