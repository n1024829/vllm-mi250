"""Byte layout and impulse tests. The production plugin is not imported."""

from hashlib import sha256

import numpy as np
import pytest
import torch

from tests.helpers import expert_layout as layout
from tests.helpers.expert_activations import observe
from tests.helpers.expert_tradeoffs import int8_dot, traffic
from vllm_cdna2.kernels.common.nvfp4.packed import Projection
from vllm_cdna2.kernels.common.reference.reference import decode


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8", "mxfp4"])
def test_storage_and_independent_addresses(fmt):
    p = Projection(fmt, 3, 96, 512, 1)
    rng = np.random.default_rng(1216)
    w, s = [rng.integers(0, 256, shape, np.uint8) for shape in (p.weight_shape, p.scale_shape)]
    for bank in (w, s):
        bank.ravel()[:256] = np.arange(256)
    before = (w.copy(), s.copy())
    data = layout.tile(p, w, s)
    assert data.nbytes == w.nbytes + s.nbytes
    bk = 128 if fmt == "nvfp4" else 64
    for e, n, k in ((0, 0, 0), (2, 95, 511), (1, 32, 128), (2, 63, 255), (0, 31, 127)):
        item = data[e, n // 32, k // bk]
        offset = (n % 32) * bk + k % bk
        assert item[offset // p.pack] == w[e, n, k // p.pack]
        assert item[32 * bk // p.pack + offset // p.group] == s[e, n, k // p.group]
    for source, old, restored in zip((w, s), before, layout.untile(p, data), strict=True):
        np.testing.assert_array_equal(restored, old)
        np.testing.assert_array_equal(source, old)
    result = layout.audit_bank(p, w, s)
    assert result["tiled_sha256"] == sha256(data).hexdigest()
    assert result["codes_sha256"] == sha256(w).hexdigest()
    assert result["scales_sha256"] == sha256(s).hexdigest()
    assert result["negative_zero_codes"] > 0
    bad = data.copy()
    bad[2, 1, 0, -1] ^= 1
    assert sha256(bad).hexdigest() != result["tiled_sha256"]
    got_w, got_s = layout.untile(p, bad)
    assert np.array_equal(w, got_w) and not np.array_equal(s, got_s)
    with pytest.raises(ValueError):
        layout.tile(p, w[:, :, ::-1], s)
    with pytest.raises(ValueError):
        layout.tile(p, w, s.astype(np.int8))
    with pytest.raises(ValueError):
        layout.untile(p, data.ravel())


@pytest.mark.parametrize("n,k", [(31, 128), (32, 96)])
def test_no_partial_tiles(n, k):
    with pytest.raises(ValueError):
        layout.geometry(Projection("nvfp4", 1, n, k, 1))


@pytest.mark.parametrize("fmt,lo,hi", [("mxfp4", 2, 252), ("mxfp8", 10, 246)])
def test_e8m0_bounds(fmt, lo, hi):
    hist = np.zeros(256, dtype=np.int64)
    hist[lo : hi + 1] = 2
    clean = layout.scale_domain(fmt, hist)
    assert clean["possible_underflow"] == clean["possible_overflow"] == clean["invalid"] == 0
    hist[[lo - 1, hi + 1, 255]] = [4, 5, 6]
    dirty = layout.scale_domain(fmt, hist)
    assert (dirty["possible_underflow"], dirty["possible_overflow"], dirty["invalid"]) == (4, 5, 6)


def test_e4m3_scale_classes_and_signed_nibbles():
    p = Projection("nvfp4", 1, 32, 128, 1)
    w = np.full(p.weight_shape, 0x88, np.uint8)
    s = np.arange(256, dtype=np.uint8).reshape(p.scale_shape)
    result = layout.audit_bank(p, w, s)
    assert result["negative_zero_codes"] == 2 * w.size
    assert result["scales"]["negative_zero"] == 1
    assert result["scales"]["invalid"] == 2
    assert result["scales"]["negative"] == 126


@pytest.mark.parametrize("nv,dtype,first", [(True, torch.float16, 1024), (False, torch.bfloat16, 128)])
def test_activation_exposure(nv, dtype, first):
    stats = {}
    values = torch.tensor([0, -32768, first, 1, first - 1, -32767], dtype=torch.int16).view(dtype)
    observe(stats, values, nv)
    observe(stats, values[:2], nv)
    assert stats == dict(calls=2, words=8, zero=4, min_nonzero_bits=1, subnormal=3)
    with pytest.raises(ValueError, match="dtype"):
        observe(stats, values, not nv)
    with pytest.raises(ValueError, match="Invalid"):
        observe(stats, torch.tensor([float("inf")], dtype=dtype), nv)


@pytest.mark.parametrize("fmt", ["mxfp8", "nvfp4"])
def test_output_identifiers_and_faults(fmt):
    p = Projection(fmt, 1, 2304, 128, 1)
    x, w, s, y = layout.fingerprint(p)
    assert len(np.unique(y.T, axis=0)) == 2304

    # Independent scalar decoder. All responses are exactly representable.
    def project(raw, scales):
        weights = decode(raw.tobytes(), scales.tobytes(), n=p.n, k=p.k, fmt=fmt)
        selected = np.asarray(weights, np.float32)[:, np.flatnonzero(x.any(axis=0))].T
        return (selected.view(np.uint32) >> 16).astype(np.uint16)

    np.testing.assert_array_equal(project(w, s), y)
    for bad_w, bad_s in (
        (w, np.roll(s, 1, axis=2)),
        (np.roll(w, 16, axis=1), s),
        (np.roll(w, 16, axis=1), np.roll(s, 16, axis=1)),
    ):
        assert not np.array_equal(project(bad_w, bad_s), y)


def test_corrupted_inverse_fails_closed(monkeypatch):
    p = Projection("mxfp8", 1, 32, 64, 1)
    w, s = [np.ones(shape, np.uint8) for shape in (p.weight_shape, p.scale_shape)]
    monkeypatch.setattr(layout, "untile", lambda *args: (w, s ^ 1))
    with pytest.raises(ValueError, match="not lossless"):
        layout.audit_bank(p, w, s)


@pytest.mark.parametrize("n", [1, 16, 17, 32, 33, 48, 63, 64, 65, 512])
def test_prefill_reuse_costs(n):
    ids = np.tile(np.arange(8), (2, n, 1))
    formats = ["nvfp4", "mxfp8"]
    result = traffic(ids, formats)
    assert result["control"]["reads"] == 16 * ((n + 15) // 16)
    assert result["pair"]["reads"] == result["fixed32"]["reads"] == 16 * ((n + 31) // 32)
    assert result["pair"]["executed_rows"] == result["up_to_64"]["executed_rows"]
    assert result["fixed64"]["executed_rows"] == 16 * 64 * ((n + 63) // 64)
    assert result["up_to_64"]["logical_bytes"] == result["fixed64"]["logical_bytes"]
    assert result["control"]["logical_bytes"] == 8 * ((n + 15) // 16) * 2304 * (2304 + 1152) * 51 // 32
    assert all(row == result["control"] for row in traffic(ids, formats, eligible=False).values())
    ids[0, 0, 0] = 1
    with pytest.raises(ValueError):
        traffic(ids, formats)


def test_int8_exact_codes_and_changed_activations():
    # Exhaust both nibbles and all scales used here with unit impulses.
    raw = np.arange(256, dtype=np.uint8).reshape(8, 32)
    scales = np.tile(np.array([126, 128], np.uint8), (8, 1))
    expected = decode(raw.tobytes(), scales.tobytes(), n=8, k=64, fmt="mxfp4")
    got, _ = int8_dot(np.eye(64, dtype=np.float32), raw, scales)
    np.testing.assert_array_equal(got.T, expected)
    # An exactly representable 1/256 value disappears next to an outlier.
    x = np.zeros((2, 64), np.float32)
    x[0, :2] = [1, 1 / 256]
    w = np.zeros((1, 32), np.uint8)
    w[0, 0] = 0x20
    s = np.full((1, 2), 127, np.uint8)
    actual, q = int8_dot(x, w, s)
    assert not actual.any() and q[0, 0, 1] == 0 and not q[1].any()
    x[0, 1] = np.nan
    with pytest.raises(ValueError):
        int8_dot(x, w, s)
    s[0, 1] = 255
    with pytest.raises(ValueError):
        int8_dot(np.zeros_like(x), w, s)
