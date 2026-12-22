"""Depth-one accounting on forced decisions only."""

import pytest

from vllm_cdna2.models.mistral5_nano import mtp_replay as replay


def forced():
    tokens = [10, 11, 12, 13, 14]
    return dict(
        emitted=tokens,
        events=[
            dict(position=4, proposed=[11], target=[11, 12], accepted=1, bonus=True, emitted=(11, 12)),
            dict(position=6, proposed=[90], target=[13, 14], accepted=0, bonus=False, emitted=(13,)),
        ],
    )


def test_visited_rounds_only():
    result = forced()
    assert replay.summarize(result, 4, result["emitted"]) == dict(
        proposed=2,
        accepted=1,
        corrections=1,
        bonuses=1,
        seed=1,
        tail=1,
        emitted=3,
        emitted_per_round=1.5,
        break_even=1.5,
    )
    result["events"][1].update(proposed=[13], accepted=1, bonus=True, emitted=(13, 14))
    counts = replay.summarize(result, 4, result["emitted"])
    assert counts["tail"] == counts["corrections"] == 0
    assert counts["accepted"] == counts["break_even"] == 2


@pytest.mark.parametrize(
    "change",
    [
        dict(position=5),
        dict(proposed=[13, 14]),
        dict(target=[14, 13]),
        dict(accepted=1),
        dict(bonus=True),
        dict(emitted=(90,)),
    ],
)
def test_bad_verification_window(change):
    result = forced()
    result["events"][1].update(change)
    with pytest.raises(ValueError):
        replay.summarize(result, 4, result["emitted"])


def test_incomplete_trace_or_wrong_lock(tmp_path):
    result = forced()
    result["events"].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        replay.summarize(result, 4, result["emitted"])
    (tmp_path / "nano-plan.json").write_text("{}")
    with pytest.raises(ValueError, match="inputs"):
        replay.locked(tmp_path)
