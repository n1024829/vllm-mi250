"""Counterfactual width scheduling uses only the draft's own confidence."""
from collections import Counter

import pytest

from scripts import mini_adaptive as a


def point(matches=0, direct=0, p=.9):
    return dict(seven=matches, direct=direct, confidence=[p]*7, different=direct != min(4,matches))


def test_expected_extra_matches_and_joint_decision():
    assert a.potential([.5]*7) == pytest.approx(1/32+1/64+1/128)
    assert a.choose([[0]*7], 0) == "seven"
    assert a.choose([[0]*7, [1]*7], 3) == "seven"
    assert a.choose([[1]*7, [0]*7], 3) == "seven"
    assert a.choose([[.1]*7], .5) == "trim"


def test_only_direct_four_changes_the_proposals():
    seq = [point(7,0)] + [point(0,0) for _ in range(6)]
    a.validate(seq)
    seven, trim, direct = [a.simulate([seq], k) for k in a.FIXED]
    assert seven["rounds"] == 1 and seven["emitted"] == seven["accepted"] == 7
    assert trim["rounds"] == 3 and trim["draft_rows"] == 24 and trim["target_rows"] == 15
    assert direct["rounds"] == 7 and direct["draft_rows"] == direct["target_rows"] == 35
    assert a.simulate([seq], 0.) == seven and a.simulate([seq], 3.01) == trim


def test_retired_slot_cannot_affect_width_or_cost():
    first = [point(1,1,1)]
    second = [point(0,0,0)]*3
    row = a.simulate([first,second], .2)
    assert (row["rounds"], row["seven2"], row["trim1"], row["emitted"]) == (3,1,2,4)
    assert row["target_rows"] == 26 and row["draft_rows"] == 32
    assert a.simulate([second, first], .2) == row
    costs = dict(a.sensitivity()["0.8"], overhead1=.01, overhead2=.05)
    assert a.cost(row, costs, True) == pytest.approx(1.55+2*.81)


def test_exclude_whole_group_when_fitting_and_charge_policy_overhead():
    table = {name:{k:Counter(seven1=7) for k in a.FIXED+a.GRID} for name in ("a","b")}
    table["a"][.1] = Counter(trim1=2)
    table["b"][.5] = Counter(trim1=1)
    costs = a.sensitivity()["0.9"]
    result = a.evaluate(table, costs)
    assert result["folds"] == {"a":.5,"b":.1}
    assert result["relative_to_seven"] == 1
    assert a.evaluate(table, dict(costs, overhead1=8))["refit_for_future_data"] == "seven"


@pytest.mark.parametrize("fault", [dict(seven=2), dict(direct=-1), dict(direct=True),
                                   dict(direct=1, different=False), dict(confidence=[1.]*4),
                                   dict(confidence=[float("nan")]*7), dict(confidence=[False]*7)])
def test_invalid_points(fault):
    with pytest.raises(ValueError):
        a.validate([dict(point(), **fault)])


@pytest.mark.parametrize("fault", [dict(trim1=0), dict(direct2=-1), dict(overhead2=float("inf")),
                                   dict(seven1=False), dict(overhead1=-.01)])
def test_reject_invalid_costs(fault):
    with pytest.raises(ValueError):
        a.check_costs(dict(a.sensitivity()["1.0"], **fault))
