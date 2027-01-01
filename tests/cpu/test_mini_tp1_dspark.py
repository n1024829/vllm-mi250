"""Cross-check worker verifier steps against the device-side attention counter."""

import pytest

from scripts import mini_tp1_dspark as study


def snapshots():
    return [
        dict(phase=name, visits=count, errors=0, codes=[["reader", "merge"]])
        for name, count in zip((*study.CASES, "fence"), (48, 64, 88, 120, 136), strict=True)
    ]


def test_graph_replay_proof():
    study.validate_replay(snapshots(), [2, 3, 4, 2])
    for counts in ([2, 3, 4], [2, 3, 4, 2, 1], [1, 3, 4, 2], [2, 0, 4, 2]):
        with pytest.raises(ValueError):
            study.validate_replay(snapshots(), counts)
    with pytest.raises(ValueError):
        study.validate_replay(snapshots()[:-1], [2, 3, 4, 2])


@pytest.mark.parametrize(
    "change",
    [dict(errors=1), dict(visits=72), dict(phase="first"), dict(codes=[]), dict(codes=[["wrong", "merge"]])],
)
def test_replay_corruption(change):
    data = snapshots()
    data[2].update(change)
    with pytest.raises(ValueError):
        study.validate_replay(data, [2, 3, 4, 2])
