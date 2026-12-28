import json

import pytest

from vllm_cdna2.io import digest
from vllm_cdna2.models.mistral5_nano import quality as q


def witness():
    case = dict(answer="4")
    row = dict(
        fixture=digest(case),
        kl=[0.0] * 32,
        overlap=[10] * 32,
        delta_nll=[0.0] * 32,
        reference_nll=[1.0] * 32,
        trial_nll=[1.0] * 32,
        winner_error=[0.0] * 32,
        near=1,
        high=0,
        flips={32: 0.01},
        first=None,
        free_max=0.0,
        reference_stop="stop",
        trial_stop="stop",
        reference_correct=True,
        trial_correct=True,
        within=True,
    )
    return case, row


def test_serialized_flip_margin_keeps_threshold_and_positions():
    case, row = witness()
    q.check_record(case, row)
    restored = json.loads(json.dumps(row))
    q.check_record(case, restored)
    restored.update(near=0, high=1, flips={"32": q.MARGIN}, within=False)
    q.check_record(case, restored)
    assert not q.within_limits(restored)


@pytest.mark.parametrize(
    "change",
    [
        dict(overlap=[11] * 32),
        dict(kl=[-1.0] * 32),
        dict(delta_nll=[False] * 32),
        dict(trial_nll=[1.001] * 32),
        dict(reference_nll=[-1.0] * 32),
        dict(flips={"32": q.MARGIN}),
        dict(flips={"0": 0.01}),
        dict(flips={32: 0.01, "32": 0.01}, near=2),
        dict(near=True),
        dict(reference_stop="unknown", trial_stop="unknown"),
        dict(reference_correct=1),
        dict(first=False),
        dict(free_max=-0.5),
    ],
)
def test_invalid_measurements_cannot_pass_review(change):
    case, row = witness()
    with pytest.raises(ValueError):
        q.check_record(case, row | change)
