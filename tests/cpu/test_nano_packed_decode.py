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


def test_long_step_keeps_index_and_writes(monkeypatch):
    from types import SimpleNamespace as Box

    from scripts import nano_packed_decode as study

    calls = []
    ids = object()
    output = object()
    query = Box(shape=(1, 16, 256))
    batch = Box(maximum=4096, slots=[42])
    ordered = Box(context_limit=4096, lut=object())

    def select(*args):
        calls.append(("select", *args))
        return ids

    def launch(*args):
        calls.append(("launch", *args))
        return output

    pages = Box(
        draft=False,
        index_mode="scalar",
        p=1408,
        write=lambda *args: calls.append(("write", *args)),
        select=select,
    )
    monkeypatch.setattr(study, "launch", launch)

    def invoke():
        return study.long_step(
            ordered,
            pages,
            batch,
            query,
            "kv",
            "iq",
            "key",
            "weights",
            observe=lambda *args: calls.append(("observe", *args)),
        )

    for obj, key, value in (
        (ordered, "context_limit", 8192),
        (pages, "draft", True),
        (pages, "index_mode", "mfma"),
        (pages, "p", 2048),
        (batch, "maximum", 128),
        (batch, "maximum", 2048),
        (batch, "slots", [42, 43]),
        (query, "shape", (2, 16, 256)),
    ):
        with monkeypatch.context() as change:
            change.setattr(obj, key, value)
            with pytest.raises(ValueError):
                invoke()
        assert not calls
    assert invoke() is output
    assert calls == [
        ("write", batch, "key", "kv"),
        ("select", batch, "iq", "weights"),
        ("launch", (pages, batch, query, ids, ordered.lut), 2048, True),
        ("observe", ids, output),
    ]
