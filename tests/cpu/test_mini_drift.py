from types import SimpleNamespace

import pytest

from vllm_cdna2.models.inkling2_mini import drift


@pytest.mark.parametrize(
    "arm,profile,splits,tiles",
    [("default", "default", 26, 17), ("untuned", "untuned", 0, 1), ("unsplit", "default", 1, 17)],
)
def test_decode_launch(arm, profile, splits, tiles):
    assert drift.PROFILES[arm] == profile
    capture = dict(partial=SimpleNamespace(ndim=4, shape=(15, tiles, 24, 128)), decode_splits=splits)
    assert drift.check_launch(arm, capture) == dict(decode_splits=splits, tiles=tiles)
    for other in set(drift.ARMS) - {arm}:
        with pytest.raises(ValueError, match="Unexpected"):
            drift.check_launch(other, capture)
    with pytest.raises(ValueError, match="Unexpected"):
        drift.check_launch(arm, dict(capture, decode_splits=1 if splits == 0 else 0))
    capture["partial"].shape = (14, tiles, 24, 128)
    with pytest.raises(ValueError, match="Invalid"):
        drift.check_launch(arm, capture)


def detail():
    for layer, stages in (
        (0, (*drift.INPUTS, "gated_output")),
        (5, ("conv_x", "taps", "history_0", "history_1", "history_2", "history_3", "rounded")),
    ):
        for stage in stages:
            differences = {
                "gated_output": {2: 16, 5: 139, 6: 115},
                "conv_x": {5: 183},
                "history_1": {6: 183},
                "rounded": {6: 13},
            }
            rows = [dict(position=p, differing=differences.get(stage, {}).get(p, 0)) for p in range(2, 17)]
            yield dict(layer=layer, loop_pass=0, stage=stage, rows=rows, width=3072)


def test_adjacent_positions_are_distinct():
    result = drift.detail_counts(detail())
    assert [r["gated_output"] for r in result["layer0"].values()] == [16, 139, 115]
    current = result["layer5_position6"]
    assert current["history_1"] == result["layer5_position5"]["conv_x"] == 183
    assert current["conv_x"] == 0 and current["rounded"] == 13


def test_detail_requires_complete_unique_rows():
    data = list(detail())
    with pytest.raises(ValueError, match="Duplicate"):
        drift.detail_counts(data + data)
    data[0]["rows"].pop()
    with pytest.raises(ValueError, match="incomplete"):
        drift.detail_counts(data)
    data = list(detail())
    data[-1]["rows"][1]["differing"] = 3073
    with pytest.raises(ValueError, match="Invalid"):
        drift.detail_counts(data)
