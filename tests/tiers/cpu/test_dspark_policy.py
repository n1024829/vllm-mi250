"""End-of-sequence, offset and selection checks for CPU-only draft replay."""
import pytest

from scripts.dspark_policy import aggregate, analyse, compare, cost, cross_validate, replay, schedule, validate


def point(primary=0, alternate=0, probability=.8):
    return dict(first_rank=1 if primary else 2 if alternate else 3, main=primary, alternate=alternate,
                confidence=[probability]*7, second_probability=.15, phase="answer")


def test_terminal_acceptance_has_no_bonus_and_no_extra_round():
    steps, widths, offsets = replay([point(3), point(2), point(1)], ("fixed", 7))
    assert (steps["accepted"], steps["emitted"], steps["bonus_or_correction"]) == (3, 3, 0)
    assert offsets == [0] and widths == {"7+0":1} and steps["rows"] == 8


def test_fork_changes_which_anchors_are_reached():
    data = [point(0, 2), point(), point(), point(1), point(), point(1)]
    validate(data)
    plain = replay(data, ("fixed", 7))
    fork = replay(data, ("fork", (5, 2)))
    assert plain[2] == [0, 1, 2, 3, 5] and fork[2] == [0, 3, 5]
    assert fork[0]["alternate_steps"] == 1 and fork[0]["alternate_matches"] == 2
    assert fork[0]["proposals"] == 7*3 and fork[0]["emitted"] == plain[0]["emitted"] == 6


def test_leaf_at_second_choice_can_cost_an_extra_round():
    data = [point(0, 1), point(4), point(), point(), point(), point()]
    plain = replay(data, ("fixed", 7))
    fork = replay(data, ("fork", (7, 1)))
    assert fork[0]["steps"] > plain[0]["steps"]
    assert fork[0]["rows"] == 9*fork[0]["steps"]


def test_adaptation_cannot_peek_at_truth():
    blind = dict(second_probability=.15, confidence=[.9, .8, .1, .9, .9, .9, .9])
    assert schedule(blind, ("adaptive", .1)) == (2, 0)
    assert schedule(blind, ("adaptive", 0)) == (7, 0)
    assert schedule(blind, ("four_or_seven", .1)) == (4, 0)
    assert schedule(blind, ("replace_last", None)) == (6, 1)
    assert schedule(blind, ("conditional", .2)) == (7, 0)
    assert schedule(point(1, probability=.99), ("replace_last", None)) == (7, 0)


def test_cross_validation_leaves_the_entire_prompt_out():
    opts = [("fixed", 7), ("fixed", 1)]
    easy, hard = [point(k) for k in range(7,0,-1)], [point()]*7
    table = {key:{opt:replay(rows, opt) for opt in opts} for key,rows in [("easy",easy),("hard",hard)]}
    cv = cross_validate(table, opts, .5)
    assert cv["chosen"] == {"easy":1, "hard":7}
    assert cv["steps"] == 11 and cv["emitted"] == 14


def test_cost_break_even():
    control = {"rows":80, "steps":10}
    trial = {"rows":48, "steps":12}
    f = compare(trial, control)["break_even_row_fraction"]
    assert f == pytest.approx(1/3)
    assert cost(trial, f) == pytest.approx(cost(control, f))


@pytest.mark.parametrize("bad", [point(1, 1), point(2), point(0, 2), point(probability=float("nan"))])
def test_reject_corrupt_prefixes(bad):
    with pytest.raises(ValueError):
        validate([bad])


def test_group_counts_and_early_window_boundaries():
    pts = [point(min(i,7)) for i in reversed(range(1,11))]
    sample = dict(points=pts, frame=dict(reasoning=0, calls=0),
                  target=dict(tokens=11, finish="stop", saved_prefix_tokens=8))
    out = analyse({"x":sample, "y":sample})
    groups = out["diagnostic"]["groups"]
    assert groups["all"]["prefixes"] == 20 and groups["later"]["prefixes"] == 6
    assert groups["within_early_window"]["full_windows"] == 2
    assert out["baseline"]["steps"] == 4 and out["baseline"]["emitted"] == 20
    assert out["sweeps"]["adaptive"]["0"]["steps"] == out["baseline"]["steps"]
    assert aggregate([replay(pts, ("fixed", 4))])["rows"] == 10
