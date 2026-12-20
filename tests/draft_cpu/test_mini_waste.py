import numpy as np
import pytest

from tests.helpers.mini_waste import account, replay


def test_duplicate_and_retention_cost():
    arrays = {k: np.broadcast_to(np.arange(8) + n, (2, 16, 8)) for k, n in (("a", 0), ("b", 8))}
    rows = replay(arrays, ["a", "b"], [(0, 0), (0, 1)])
    assert all(r["read"] == r["overhead"] == r["net"] == 0 for r in rows["1/8/prior/0"]["scenarios"])
    c = rows["0/16/prior/2"]["counts"]
    assert c["picks"] == 32 and c["hits"] == c["unique"] == 2
    a = account(c, 10000, 0.5)
    assert a["useful"] == a["wasted"] == 10000 and a["duplicate"] == 300000
    assert account(c, 10000, 0.5, suppress=False)["break_even"] > a["break_even"]
    assert account(c, 10000, 1)["break_even"] == a["break_even"] / 2
    with pytest.raises(ValueError):
        replay(arrays, ["a", "a"], [(0, 0), (0, 1)])
