import numpy as np
import pytest

from scripts.mini_reader_replay import CASES, differences, inputs, oracle, replay, run


def test_layout_is_exact_but_score_grouping_can_propagate():
    result = run()
    assert result["checked"] == 96
    assert result["grouping"]["score"] > 0
    assert result["grouping"]["merged"] > 0
    for experiment in result["isolated"].values():
        assert experiment["score"] == experiment["peak"] == 0
        assert experiment["partial"] > 0
    assert result["isolated"]["pv_width"]["mass"] == 0


def test_bad_second_page_is_detected_and_reversible():
    data = inputs(*CASES[-1])
    ref = replay(data, 0, 7)
    bad = replay(data, 0, 7, wrong_page=True)
    assert differences(ref, bad)["score"]["first"] == (0, 0, 32)
    with pytest.raises(AssertionError):
        oracle(data, 0, 7, bad)
    assert not differences(ref, replay(data, 0, 7, transposed=True))
    assert np.isneginf(ref["mass"][2, :9]).all()
    assert not ref["partial"][2, :9].any()
    assert replay(data, 3, 7) == {}


def test_replacement_is_private_and_old_state_cannot_pass():
    data = inputs(*CASES[2])
    other = replay(data, 1, 4)
    before = replay(data, 0, 4)
    table = data[5]
    table[0, 1] = len(data[4]) - 1
    after = replay(data, 0, 4, transposed=True)
    oracle(data, 0, 4, after)
    assert differences(before, after)["score"]["first"] == (0, 0, 32)
    assert not differences(other, replay(data, 1, 4))
