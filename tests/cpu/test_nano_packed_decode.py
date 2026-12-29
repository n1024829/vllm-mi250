"""CPU layout checks for the one-row ordered attention comparison."""

import pytest

from scripts.nano_packed_decode import LENGTHS, PAGE, TOP, Case


@pytest.mark.parametrize("width", LENGTHS)
def test_selected_rows_and_table_reuse(width):
    for length in LENGTHS[width]:
        a, b = Case(width, length), Case(width, length, True)
        ids = a.selection()
        n = min(length, TOP)
        assert ids == b.selection()
        assert len(ids) == TOP and ids[n:] == (-1,) * (TOP - n)
        assert len(set(ids[:n])) == n <= width
        assert min(ids[:n]) >= 0 and max(ids[:n]) == length - 1
        if n == length:
            assert ids[:n] == tuple(range(length))
        else:
            assert list(ids) != sorted(ids)
            assert {x // PAGE for x in ids} == set(range(1 + (length - 1) // PAGE))
        for x in ids[:n]:
            assert a.slot(x) != b.slot(x)
            for case in a, b:
                block, off = divmod(case.slot(x), PAGE)
                assert off == x % PAGE and block == case.table[x // PAGE] in (1, 3, 5)
        for pos in (-1, length):
            with pytest.raises(ValueError):
                a.slot(pos)


@pytest.mark.parametrize("bad", [(64, 1), (128, 0), (128, 129), (2048, 4097), (128, True), (128, 7, 1)])
def test_bad_row_layout(bad):
    with pytest.raises(ValueError):
        Case(*bad)
