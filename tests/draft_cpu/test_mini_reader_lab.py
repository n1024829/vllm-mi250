"""Offline checks for the component comparison. GPU evidence is separate."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.mini_reader_lab import delta, load, reader, rounding


def test_both_roundings():
    # Short products are exact in binary64 here. Only the intermediate FP32 product changes.
    dot = np.array([1.25, 2.75, -1.5, 0.125], dtype="f")
    bias = np.array([0.125, -0.25, 0.75, 0.25], dtype="f")
    x = dot.astype(float) * float(np.float32(128**-0.5 * math.log2(math.e)))
    y = bias.astype(float) * float(np.float32(math.log2(math.e)))
    a, b = rounding(dot, bias)
    np.testing.assert_array_equal(
        a, [np.float32(u + float(np.float32(v))) for u, v in zip(x, y, strict=True)]
    )
    np.testing.assert_array_equal(
        b, [np.float32(float(np.float32(u)) + v) for u, v in zip(x, y, strict=True)]
    )
    assert delta(a, b)["count"] > 0
    assert not delta(a, a.copy())


def test_delta_preserves_signed_zero_and_masks():
    a = np.array([0.0, -np.inf, 1], dtype="f")
    b = np.array([-0.0, -np.inf, 2], dtype="f")
    diff = delta(a, b)
    assert diff["first"] == [0] and diff["count"] == 2
    assert diff["abs_p50_p99_max"] == [0.5, 0.99, 1.0]
    for invalid in (np.nan, np.inf, 1.0):
        b[1] = invalid
        with pytest.raises(ValueError):
            delta(a, b)


def test_pinned_inputs(tmp_path):
    (tmp_path / "attention.py").write_text("unexpected")
    with pytest.raises(ValueError, match="Unverified"):
        load(tmp_path)


def test_rewrite_requires_unique_sites():
    source = "def _reader_kq16():\n    s = tl.trans(tl.dot(k, tl.trans(q))) * scale_log2\n    s = s + bias.to(tl.float32) * 1.4426950408889634"
    fake = SimpleNamespace(reconstruct=lambda text, arm, width: (text, {}))
    assert reader(fake, source, "kq16") == source
    forced = reader(fake, source, "kq16_fma")
    assert "tl.fma(s, scale_log2," in forced and "Trace" not in forced
    with pytest.raises(ValueError):
        reader(fake, source + source, "kq16_fma")
