"""Exact, signed operand references and whole-bank fallback boundaries."""

from hashlib import sha256

import numpy as np
import pytest

from tests.helpers import expert_candidates as candidates
from tests.helpers import expert_operands as operands


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
def test_every_legal_pair_and_fallback(fmt):
    fixtures = list(candidates.fixtures(fmt))
    assert sum(case[-1] for case in fixtures) == 65536
    for name, raw, scales, expected, pairs in fixtures:
        assert candidates.eligible(fmt, raw, scales) == (name == "direct")
        if name == "direct":
            assert pairs == (30464 if fmt == "nvfp4" else 60198)
            assert sha256(expected).hexdigest() == operands.fingerprint(fmt, raw, scales)
            assert (expected == 0x8000).any()
            cleared = expected.copy()
            cleared[cleared == 0x8000] = 0
            with pytest.raises(AssertionError):
                candidates.compare_words(fmt, cleared, expected)
        else:
            with pytest.raises(ValueError):
                operands.fingerprint(fmt, raw, scales)
            with pytest.raises(AssertionError):
                candidates.compare_words(fmt, np.zeros_like(expected), expected)


@pytest.mark.parametrize("fmt,group,low,high", [("nvfp4", 8, 8, 126), ("mxfp8", 32, 10, 246)])
def test_whole_bank(fmt, group, low, high):
    raw = np.zeros((2, 3, group * 2), dtype=np.uint8)
    scales = np.array([low, high] * 6, dtype=np.uint8).reshape(2, 3, 2)
    assert candidates.eligible(fmt, raw, scales)
    for code in (0, low - 1, high + 1, 255):
        scales[-1, -1, -1] = code
        assert not candidates.eligible(fmt, raw, scales)
    scales[-1, -1, -1] = high
    for code in (127, 255):
        raw[-1, -1, -1] = code
        assert candidates.eligible(fmt, raw, scales) == (fmt == "nvfp4")
    for invalid in (raw[:, :, ::2], raw[:-1], raw.astype(np.int8), raw[:0]):
        with pytest.raises(ValueError):
            candidates.eligible(fmt, invalid, scales)


def test_last_chunk_nan_and_single_scale_mutation():
    raw = np.full((1, 1, 2**22 + 32), 56, dtype=np.uint8)
    scales = np.full((1, 1, raw.size // 32), 127, dtype=np.uint8)
    before = operands.fingerprint("mxfp8", raw, scales)
    assert before == sha256(np.full(raw.shape, 0x3F80, np.uint16)).hexdigest()
    scales[0, 0, -1] = 128
    assert before != operands.fingerprint("mxfp8", raw, scales)
    raw[0, 0, -1] = 255
    assert not candidates.eligible("mxfp8", raw, scales)


def test_packed_order_and_compensation():
    raw = np.full((2, 8), 0x18, dtype=np.uint8)
    scales = np.array([[56], [64]], dtype=np.uint8)
    expected = np.array([[0x8000, 0x3800] * 8, [0x8000, 0x3C00] * 8], dtype=np.uint16)
    assert operands.fingerprint("nvfp4", raw, scales) == sha256(expected).hexdigest()
    assert operands.fingerprint("nvfp4", raw, scales[::-1].copy()) != sha256(expected).hexdigest()
