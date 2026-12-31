"""Fixed-interval bounds for #263, including nested launches and gaps."""

import pytest

from scripts.nano_retained_profile import exposed


def replay():
    return dict(
        mode="decode",
        sequence_aligned=True,
        busy_us=12,
        kernel_count=7,
        components={
            "projections": dict(launches=3, busy_us=8),
            "routing": dict(launches=1, busy_us=4),
            "unattributed": dict(launches=2, busy_us=5),
            "other": dict(launches=1, busy_us=2),
        },
    )


INTERVALS = [
    (0, 5, "projections"),
    (1, 3, "projections"),
    (5, 8, "projections"),
    (4, 8, "routing"),
    (2, 5, "unattributed"),
    (10, 12, "unattributed"),
    (13, 15, "other"),
]
GROUPS = {"dense": {"projections"}, "router": {"routing"}, "both": {"projections", "routing"}}


def test_overlapped_groups_and_unmapped_time():
    result = exposed(replay(), reversed(INTERVALS), GROUPS)
    assert result == {
        "dense": dict(lower_us=2, upper_us=8),
        "router": dict(lower_us=0, upper_us=4),
        "both": dict(lower_us=5, upper_us=12),
    }


@pytest.mark.parametrize(
    "change",
    [
        dict(kernel_count=6),
        dict(sequence_aligned=False),
        dict(mode="capture"),
        dict(busy_us=13),
    ],
)
def test_inconsistent_trace(change):
    with pytest.raises(ValueError):
        exposed(dict(replay(), **change), INTERVALS, GROUPS)


@pytest.mark.parametrize("change", [dict(launches=2), dict(busy_us=7)])
def test_bad_component_totals(change):
    summary = replay()
    summary["components"]["projections"].update(change)
    with pytest.raises(ValueError):
        exposed(summary, INTERVALS, GROUPS)


@pytest.mark.parametrize("start", [-1, 5, 6, True, float("nan"), float("inf")])
def test_bad_timestamp(start):
    with pytest.raises(ValueError):
        exposed(replay(), [(start, 5, "projections"), *INTERVALS[1:]], GROUPS)


@pytest.mark.parametrize(
    "selection", [set(), iter(["projections"]), {"unattributed"}, {"other"}, {"unknown"}]
)
def test_invalid_group(selection):
    with pytest.raises(ValueError):
        exposed(replay(), INTERVALS, {"invalid": selection})


def test_exact_bounds_for_all_pairs_of_three_tick_intervals():
    from itertools import combinations, product

    spans = list(combinations(range(4), 2))
    names = ("projections", "routing", "unattributed")
    for choices in product(spans, repeat=3):
        data = [(a, b, name) for name, (a, b) in zip(names, choices, strict=True)]
        ticks = {k: set(range(a, b)) for a, b, k in data}
        p, r, u = (ticks[name] for name in names)
        summary = dict(
            mode="decode",
            sequence_aligned=True,
            busy_us=len(p | r | u),
            kernel_count=3,
            components={name: dict(launches=1, busy_us=len(t)) for name, t in ticks.items()},
        )
        expected = {
            "dense": dict(lower_us=len(p - r - u), upper_us=len((p | u) - r)),
            "router": dict(lower_us=len(r - p - u), upper_us=len((r | u) - p)),
            "both": dict(lower_us=len((p | r) - u), upper_us=len(p | r | u)),
        }
        assert exposed(summary, data, GROUPS) == expected
