import sys
from io import BytesIO

import pytest

from scripts.comgr_traces import main, summarize


def test_repeated_tails_and_interleaved_children():
    first = b"  12:\tcalling init: /one/libamd_comgr.so.3\n"
    other = b"  15:\tcalling init: /two/libamd_comgr.so.3\n"
    trace = first + other + first + other
    expected = dict(single_path_processes=2, multiple_path_processes=0, verified=False)
    assert summarize(BytesIO(trace)) == expected
    trace += other.replace(b"15:", b"12:") * 2
    expected.update(single_path_processes=1, multiple_path_processes=1)
    assert summarize(BytesIO(trace)) == expected
    assert summarize(BytesIO(first))["multiple_path_processes"] == 0


def test_search_and_teardown_are_not_initialization():
    trace = b"12: trying file=/one/libamd_comgr.so\n12: calling fini: /one/libamd_comgr.so\n"
    expected = dict(single_path_processes=0, multiple_path_processes=0, verified=False)
    assert summarize(BytesIO(trace)) == expected


@pytest.mark.parametrize(
    "line",
    [
        b"calling init: /private/libamd_comgr.so",
        b"12: calling init: /private/libamd_comgr.so.3 extra",
        b"12: calling init: /private/libamd_comgr.so\x00",
        b"x" * 8193,
    ],
)
def test_malformed_trace_withholds_partial_results(tmp_path, monkeypatch, capsys, line):
    path = tmp_path / "private"
    path.write_bytes(b"42: calling init: /private/libamd_comgr.so\n" + line)
    monkeypatch.setattr(sys, "argv", ["report", str(path)])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert capsys.readouterr() == ("", "Cannot interpret private trace\n")
