import pytest

from scripts import mini_sampler as study


def proof(clients, phase):
    return dict(
        clients=clients,
        phase=phase,
        seed=1,
        aggregate_tps=20,
        history={"a": [2]},
        requests=[
            dict(prompt=i, output="ok", tokens=16, finish="stop", ttft=0.3, elapsed=1, decode_tps=15)
            for i in range(clients)
        ],
    )


def test_fixed_and_natural_coverage():
    items = [dict(tool=None, held_out=False, max_tokens=128, input_ids=[i]) for i in range(8)]
    results = {phase: proof(len(group), phase) for phase, group, fixed in study.cases(items, False)}
    assert len(results) == 20
    assert sum(len(r["requests"]) for r in results.values()) == 32
    other = {phase: proof(row["clients"], phase) for phase, row in results.items()}
    other["natural-4-0"]["requests"][0]["finish"] = "length"
    other["fixed-4-0"]["history"] = {"a": [0]}
    summary = study.compare(results, other)
    assert summary["natural-4"]["lost_completions"]
    assert summary["fixed-4"]["matched_histories"] == 1
    assert summary["natural-1"]["joint_elapsed_ratio"]["median"] == 1
    other["natural-4-1"]["seed"] = 2
    with pytest.raises(ValueError, match="Changed"):
        study.compare(results, other)


def test_rollback_requires_rejection_and_replay():
    a, b = proof(4, "before"), proof(4, "after")
    with pytest.raises(ValueError, match="rejection"):
        study.rollback([a], [b], {i: [7, 7] for i in range(4)}, {i: [7, 7] for i in range(4)})
    counts = {i: [2, 7] for i in range(4)}
    study.rollback([a], [b], counts, {i: [7, 7] for i in range(4)})
    study.rollback([a], [b], {i: [7, 7] for i in range(4)}, {i: [2, 7] for i in range(4)})
    b["requests"][1]["output"] = "drift"
    with pytest.raises(ValueError, match="replay"):
        study.rollback([a], [b], counts, {i: [7, 7] for i in range(4)})


def test_missing_returns_fail(tmp_path):
    with pytest.raises(ValueError, match="returns"):
        study.check_positions(tmp_path, "before")


def test_assessment_blocks_lost_or_slow_and_requires_gain():
    base = {
        "natural-4": {
            "lost_completions": False,
            "ttft_ratio": 1.0,
            "greedy": {"aggregate_tps": {"median": 20}},
            "probabilistic": {"aggregate_tps": {"median": 21}},
        },
        "natural-1": {
            "lost_completions": False,
            "ttft_ratio": 1.0,
            "joint_elapsed_ratio": {"median": 1.0},
        },
    }
    good = study.assess(base)
    assert good["blocking"] == [] and good["candidate"]
    bad = {**base, "natural-4": {**base["natural-4"], "lost_completions": True}}
    assert study.assess(bad)["blocking"]
    slow = {**base, "natural-1": {**base["natural-1"], "ttft_ratio": 1.06}}
    assert study.assess(slow)["blocking"]
