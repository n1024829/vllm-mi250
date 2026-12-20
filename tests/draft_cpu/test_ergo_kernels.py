"""Small independent controls for the full-layer offline kernel experiments."""

import numpy as np
import pytest

from tests.helpers import ergo_cpu_order as ordered
from tests.helpers import ergo_kernel_model as wave
from tests.helpers.fusion_reference import bf, unpack


@pytest.mark.parametrize(
    "lo,hi,folded,integer",
    [
        (0, 123, False, False),
        (1, 125, False, False),
        (2, 240, True, True),
        (99, 123, True, True),
        (2, 241, False, True),
        (2, 252, False, True),
        (2, 253, False, False),
    ],
)
def test_checked_scale_domains(lo, hi, folded, integer):
    info = wave.scale_info(np.array([[lo], [hi]], np.uint8))
    assert info == dict(count=2, lo=lo, hi=hi, folded=folded, integer=integer)


@pytest.mark.parametrize(
    "data", [np.array([0, 255], np.uint8), np.array([], np.uint8), np.array([2], np.int8)]
)
def test_unsafe_scale_storage(data):
    with pytest.raises(ValueError, match="E8M0"):
        wave.scale_info(data)


def test_mxfp4_decode_group_boundaries_and_fp32_order():
    x = np.zeros(128, np.float32)
    raw = np.zeros((2, 64), np.uint8)
    raw[0, 15:17] = [0x98, 0x62]
    raw[0, -1] = 0xF0
    s = np.array([[127, 128, 127, 126], [127] * 4], np.uint8)
    x[[31, 32, 33, 127]] = 1.0
    assert np.signbit(wave.PAIRS[8, 0])
    for method in (wave.expert, ordered.routed):
        np.testing.assert_array_equal(unpack(method(x, raw, s)), [-0.5 + 2 + 8 - 3, 0])
    x[:] = 0
    x[:3] = [2**26, 1.0, -(2**26)]
    raw.fill(0x22)
    assert unpack(wave.expert(x, raw, s)).tolist() == [1.0, 1.0]
    assert unpack(ordered.routed(x, raw, s)).tolist() == [0.0, 0.0]


def test_shared_order_and_bf16_activation_boundary():
    x = np.zeros((2, 128), np.float32)
    x[0, [0, 1, 64]] = [2**26, 1, -(2**26)]
    x[1, [0, 1, 64]] = [1, 3, -1]
    w = bf(np.ones((128, 5)))
    np.testing.assert_array_equal(unpack(ordered.shared(x, w))[:, 0], [1.0, 3.0])
    np.testing.assert_array_equal(unpack(wave.shared(x, w))[:, 0], [0.0, 3.0])
    p = np.array([1.003, -2, 0], np.float32)
    np.testing.assert_array_equal(unpack(wave.relu2(bf(p))), [1.0, 0.0, 0.0])
    assert bf(p * p)[0] != wave.relu2(bf(p))[0]


def test_desktop_inverse_order_and_zero_vector():
    x = np.random.default_rng(1216).normal(size=(8, 8192)).astype(np.float32)
    x[0] = 0
    squares = (x * x).reshape(8, 16, 16, 4, 8)
    for axis in (2, 1, 1, 1):
        squares = np.take(np.add.accumulate(squares, axis=axis), -1, axis=axis)
    expected = 1 / np.sqrt(squares / 8192 + np.float32(1.0e-12))
    np.testing.assert_array_equal(ordered.inverse(x), expected)
    assert np.isfinite(expected).all() and expected[0] == 1.0e6
    assert np.any(ordered.inverse(x) != 1 / np.sqrt((x * x).mean(axis=1) + 1.0e-12))


def test_bitwise_difference_reports_signed_zero_and_rejects_nan():
    comparison = wave.difference(bf([0.0, -0.0]), bf([0.0, 0.0]))
    assert comparison["different"] == 0 and comparison["bit_different"] == 1
    with pytest.raises(ValueError, match="Nonfinite"):
        wave.difference(bf([float("nan")]), bf([1.0]))
    with pytest.raises(ValueError, match="BF16"):
        wave.difference(np.array([1.0]), bf([1.0]))
