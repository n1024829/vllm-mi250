import numpy as np
import pytest

from tests.helpers.expert_layout import fingerprint, tile, untile
from tests.helpers.mini_adaptive import widths
from vllm_cdna2.kernels.common.nvfp4.packed import Projection


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize("k,repeat", [(2304, 8), (1152, 1)])
def test_one_bank_all_columns(fmt, k, repeat):
    p = Projection(fmt, 1, 2304, k, repeat)
    _, w, s, expected = fingerprint(p)
    assert len(set(map(tuple, expected.T))) == 2304
    bank = tile(p, w, s)
    assert bank.nbytes == w.nbytes + s.nbytes
    for restored, original in zip(untile(p, bank), (w, s), strict=True):
        assert np.array_equal(restored, original)
    bk = 128 if fmt == "nvfp4" else 64
    for bn in (16, 32):
        for array, offset, size in ((w, 0, bk // p.pack), (s, 32 * bk // p.pack, bk // p.group)):
            for col in range(0, p.n, bn):
                start = offset + (col % 32) * size
                raw = bank[0, col // 32, :, start : start + bn * size]
                values = raw.reshape(k // bk, bn, size).transpose(1, 0, 2).reshape(bn, -1)
                assert np.array_equal(values, array[0, col : col + bn])


def test_verification_transition():
    for n in (1, 8, 16, 17, 64, 4096, 8):
        assert widths(n, short=(32, 16), limit=16) == ((32, 16) if n <= 16 else (32, 32))
    for n, short, limit in [(0, (32, 16), 1), (1, (32, 8), 1), (1, (16, 16), 0)]:
        with pytest.raises(ValueError):
            widths(n, short=short, limit=limit)
