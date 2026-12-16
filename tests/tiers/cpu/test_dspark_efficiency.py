"""CPU-only arithmetic and evidence guards. No access to the historical tree."""

import hashlib
import json
from io import BytesIO
from itertools import product
from zipfile import ZipFile

import pytest

from cdna2 import speculation
from scripts import dspark_efficiency as eff
from scripts.dspark_cost import adaptive_width, prefix_bounds, prefix_histogram, renewal


def test_finite_rounds_and_bonus():
    all_accepted = renewal(9, [1.]*7, 7)
    assert all_accepted["rounds"] == 2
    assert all_accepted["accepted_before_trim"] == 14
    assert all_accepted["emitted_bonus"] == 1
    assert all_accepted["terminal_loss"] == 7
    assert all_accepted["emitted_correction"] == 0
    assert renewal(0, [0.]*7, 3)["rounds"] == 0
    assert renewal(5, [0.]*7, "adaptive")["rounds_by_width"] == {1: 0, 3: 4, 5: 0, 7: 1}
    assert [adaptive_width(p) for p in (None, 0, 1, 2, 3, 7)] == [7, 3, 3, 7, 7, 7]


def test_adaptive_vs_exhaustive_short_histories():
    # Each draw accepts either zero or all seven. In the oracle the short
    # decision uses only the last observed result, never the new draw.
    expected = {3: 0., 7: 0.}
    for draws in product((0, 7), repeat=9):
        width, remaining = 7, 9
        for a in draws:
            expected[width] += 1/512
            used = min(width, a)
            remaining -= 1 + used
            if remaining <= 0:
                break
            width = 3 if used < 2 else 7
    result = renewal(9, [.5]*7, "adaptive")
    assert all(result["rounds_by_width"][k] == n for k, n in expected.items())
    assert result["rounds"] + result["accepted_before_trim"] - result["terminal_loss"] == 9


def test_observed_start_bounds_allow_unknown_terminal_order():
    pos = [2, 2, 1, 1, 1, 0, 0]  # Two rounds with 2 and 5 accepts in unknown order.
    assert prefix_histogram(2, pos) == [0, 0, 1, 0, 0, 1, 0, 0]
    assert prefix_bounds(7, 2, pos, 7) == (7, 7)
    assert prefix_bounds(7, 2, pos, 3) == (5, 7)
    assert prefix_bounds(7, 2, pos, 1) == (3, 4)
    with pytest.raises(ValueError, match="feasible"):
        prefix_bounds(3, 2, pos, 3)
    with pytest.raises(ValueError):
        prefix_bounds(10, 2, pos, 1)


def test_clipped_extra_can_be_bonus_or_correction():
    # Two rounds accepting exactly two and seven drafts, in either order.
    c = dict(steps=2, accepted=9, **{f"pos{i}": 2 if i < 2 else 1 for i in range(7)})
    row = dict(concurrency=1, counters=c)
    assert eff.emitted_bonus_bounds(dict(row, lengths=[12])) == (1, 1)
    assert eff.emitted_bonus_bounds(dict(row, lengths=[10])) == (0, 1)
    assert eff.emitted_bonus_bounds(dict(row, lengths=[9])) == (0, 0)


def test_estimators_do_not_open_live_widths(tmp_path):
    trial = dict(method="dspark", mtp=str(tmp_path.resolve()), runtime="plugin")
    assert speculation.spec_args(trial)["num_speculative_tokens"] == 7
    for k in (1, 3, 5):
        with pytest.raises(ValueError, match="seven-token"):
            speculation.spec_args(dict(trial, num_speculative_tokens=k))


@pytest.mark.parametrize("survival", [[.1, .2] + [0]*5, [0]*6, [-1]*7, [float("nan")]*7])
def test_invalid_survival(survival):
    with pytest.raises(ValueError):
        renewal(3, survival, 1)


def example(clients):
    names = ["a", "b"][:clients]
    catalog = {key: {"max_tokens": 3} for key in names}
    result = dict(source="device", diagnostic=True, graph_only=True, eager_sha256=None,
                  draft_proofs=[], pairs=[])
    for i in (0, 1):
        phase = dict(max_live_batch=clients, accepted=clients, verified_steps=clients)
        proof = dict(mode="decode-graph", version=3, measured_steps=clients, by_phase={"measured-0": phase})
        counts = dict(steps=clients, proposed=7*clients, verified=7*clients, accepted=clients,
                      **{f"pos{j}": clients if j == 0 else 0 for j in range(7)})
        arm = dict(decode_tps=2.+i*2, throughput_tps=clients*(1+i), ttft_s=.3, total_s=3./(1+i))
        result["pairs"].append(dict(engine=i, mode="decode-graph", workload="+".join(names),
                                    concurrency=clients, generated=3 if clients == 1 else None,
                                    lengths=[3]*clients, frames=[{"finish": "length"}]*clients,
                                    held_out=[False]*clients, counters=counts, none=arm, dspark=arm))
        result["draft_proofs"].append(proof)
    return result, catalog


def test_concurrency_denominators():
    for clients in (1, 2):
        data, catalog = example(clients)
        rows = eff.checked_pairs(data, 1, clients, catalog, {})
        measured = eff.observed(rows)
        assert measured["dspark"]["medians"]["decode_tps"] == 3.
        assert measured["dspark"]["pooled_throughput_tps"] == pytest.approx(6*clients/4.5)
        if clients == 1:
            assert measured["dspark"]["pooled_decode_tps"] == pytest.approx(4/1.5)
            assert measured["round_ms"] == 750
        else:
            assert "round_ms" not in measured
            assert "pooled_decode_tps" not in measured["dspark"]


@pytest.mark.parametrize("fault", ["source", "proof", "counter", "order", "missing", "holdout", "cap"])
def test_bad_evidence(fault):
    data, catalog = example(1)
    pair = data["pairs"][0]
    if fault == "source":
        data["source"] = "synthetic"
    elif fault == "proof":
        data["draft_proofs"][1]["by_phase"]["measured-0"]["accepted"] = 0
    elif fault == "counter":
        pair["counters"]["pos2"] = 1
    elif fault == "order":
        pair["engine"] = 1
    elif fault == "missing":
        data["pairs"].pop()
    elif fault == "holdout":
        pair["held_out"] = [True]
    else:
        catalog["a"]["max_tokens"] = 4
    with pytest.raises(ValueError):
        eff.checked_pairs(data, 1, 1, catalog, {})


def test_archives_are_closed_and_pinned(tmp_path):
    buf = BytesIO()
    with ZipFile(buf, "w") as z:
        z.writestr("member", b"bad")
        z.writestr("SHA256SUMS.json", json.dumps({"member": hashlib.sha256(b"good").hexdigest()}))
    with ZipFile(buf) as z, pytest.raises(ValueError, match="corrupted"):
        eff.verify_members(z)
    assert set(eff.JOBS) == {("b0", 3, 1), ("b2", 3, 2), ("b2", 5, 1), ("b2", 5, 2)}
    dest = tmp_path / "b0/exports/native-r3-c1-graph.zip"
    dest.parent.mkdir(parents=True)
    dest.write_bytes(buf.getvalue())
    with pytest.raises(ValueError, match="Unrecognised"):
        eff.checked_job(tmp_path, ("b0", 3, 1), set())


def test_renewal_break_even_with_known_cost():
    # 8 post-first tokens, all accepted. A K=3 engine takes two paid rounds,
    # so it must cost < 20 ms to beat one 40 ms K=7 round.
    case = dict(requests=1, rounds=1, output=9, post_first=8, survival=[1]*7,
                dspark=dict(wall_s=.1, decode_s=.04))
    result = eff.estimates([case])["estimates"]
    assert result["3"]["1.0"]["break_even_ms"] == 20
    assert result["7"]["1.0"]["break_even_ms"] == 40
    assert result["7"]["1.0"]["cost_factors"]["1.0"]["total_speedup"] == 1
    assert result["3"]["1.0"]["cost_factors"]["1.0"]["total_speedup"] == pytest.approx(100/140)
