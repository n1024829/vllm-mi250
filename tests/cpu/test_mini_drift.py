import pytest

from vllm_cdna2.models.inkling2_mini import drift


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
