from dataclasses import replace

import numpy as np
import pytest

from scripts.mini_quality import SLICES, compare, evaluate, seed_range
from scripts.mini_quality_controls import make_pair, run


@pytest.mark.parametrize("fault,index", [("split", 1), ("tile", 16), ("history", 5), ("stale", 0)])
def test_detect_and_restore(fault, index):
    failed = run(fault)
    restored = run()
    for name in SLICES:
        assert failed[name]["diagnostic"] == "fail"
        assert failed[name]["first"]["first_logit"] == index
        assert restored[name]["diagnostic"] == "pass"
        assert restored[name]["positions"] == 1024
        assert restored[name]["max_gap"] == 0
        assert restored[name]["first"] is None
    if fault == "stale":
        assert failed["retrieval"]["first"]["first_token"] == 0
        assert failed["warm"]["recovery"] == 32


def test_reject_incomplete_reused_or_unstable_controls():
    name = "edit"
    c = [make_pair(name, i) for i in seed_range(name, True)]
    h = [make_pair(name, i) for i in seed_range(name, False)]
    for a, b in (
        (None, h),
        (c, h[:-1]),
        (c, h + h),
        (c, c + h),
        (c[1:], h),
        ([replace(c[0], stale=True), *c[1:]], h),
    ):
        assert evaluate(name, a, b)["diagnostic"] == "inconclusive"


def test_full_distribution_tie_breaking_and_stops():
    pair = make_pair("code", 21000)
    p = np.array([[5, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0]], dtype=float)
    q = p.copy()
    q[:, 5] += [6, 0.01]
    result = compare(replace(pair, teacher=p, candidate=q, chosen=np.array([1, 1]), generated=(1,)))
    assert result["flips"] == 2 and result["high"] == 1
    assert result["stop"] and result["answer"] and result["recovery"]
    assert np.allclose(result["top5_loss"], 0.2)
    assert (result["kl"] > 0).all()
    assert np.isclose(result["delta"][1], np.log((5 + np.exp(0.01)) / 6))


def test_reject_nonfinite_and_invalid_indices():
    pair = make_pair("warm", 61000)
    with pytest.raises(ValueError):
        compare(replace(pair, chosen=pair.chosen - 30))
    pair.candidate[0, 0] = np.nan
    with pytest.raises(ValueError):
        compare(pair)
