"""Exercise the fixed cohorts with simulated receipts, never model answers."""

import pytest

from scripts import nano_format_quality as study
from vllm_cdna2.io import digest
from vllm_cdna2.models.mistral5_nano import quality as q

CANDIDATE = "a" * 40


def test_registered_review():
    blocks = []
    records = []
    for j in range(study.BLOCKS):
        cases = {}
        rows = {}
        for name in q.SLICES:
            for i in range(88):
                size = 3584 if name == "retrieval" else 24
                case = dict(
                    id=["heldout", name, i],
                    answer=None if name == "prose" else "7",
                    teacher=[3] * 32,
                    prompt=[1, j + 3, i + 3, q.SLICES.index(name) + 3] + [9] * (size - 4),
                    protocol=q.ANSWER_PROTOCOL,
                    candidate=study.draw(CANDIDATE, j),
                )
                cases[name, i] = case
                grade = None if name == "prose" else True
                rows[name, i] = dict(
                    fixture=digest(case),
                    kl=[0.0] * 32,
                    overlap=[10] * 32,
                    delta_nll=[0.0] * 32,
                    reference_nll=[1.0] * 32,
                    trial_nll=[1.0] * 32,
                    winner_error=[0.0] * 32,
                    near=0,
                    high=0,
                    flips={},
                    first=None,
                    free_max=0.0,
                    reference_stop="stop",
                    trial_stop="stop",
                    reference_correct=grade,
                    trial_correct=grade,
                    within=True,
                    exposure=1,
                    grades=[True, True],
                    routes={"layer": dict(rows=1, membership=0, reordered=0, gaps=[0.0, 0.0])},
                    coverage={
                        arm: {
                            path: {field: dict(rows=0, first=None) for field in ("ids", "gains", "mixed")}
                            for path in ("teacher", "free")
                        }
                        for arm in ("trial", "rollback")
                    },
                )
        blocks.append(cases)
        records.append(rows)
    excluded = {digest([1, 2])}
    args = (
        CANDIDATE,
        blocks,
        excluded,
        dict(
            operation="control",
            build="mock",
            grading="blind",
            control="ordered",
            calibration="mock",
            retired="mock",
            exposure=1,
        ),
    )
    excluded.add("z" * 64)
    with pytest.raises(ValueError, match="digests"):
        study.register(*args)
    excluded.remove("z" * 64)
    registration = study.register(*args)

    def review():
        return study.review(*args, registration, records)

    assert all(v["verdict"] == "diagnostic pass" for v in review().values())
    row = records[-1]["retrieval", 87]
    row["exposure"] = 0
    with pytest.raises(ValueError, match="exposure"):
        review()
    row["exposure"] = 1
    row["routes"]["layer"]["membership"] = 1
    with pytest.raises(ValueError, match="Route"):
        review()
    row["routes"]["layer"]["membership"] = 0
    row.update(high=1, flips={32: 0.05}, within=False)
    with pytest.raises(ValueError, match="Distribution"):
        review()
    excluded.add(digest(blocks[0]["code", 0]["prompt"]))
    with pytest.raises(ValueError, match="Retired"):
        review()
