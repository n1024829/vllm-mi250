"""Synthetic long histories and damaged trace checks without checkpoints."""

import math

import pytest
import torch

from vllm_cdna2.models.mistral5_nano import history_audit as history


@pytest.mark.parametrize("tile", [1, 2, 7, 15, 32])
def test_fp64_tiles_ties_and_partial_tail(tile):
    gen = torch.Generator().manual_seed(8)
    h = torch.randint(-8, 9, (7, 16), generator=gen).bfloat16()
    w = torch.randint(-8, 9, (33, 16), generator=gen).bfloat16()
    w[[0, 7, 32]] = h[0] * 32
    ids, scores, margins = history.project(h, w, tile=tile)
    assert ids[0] == 0 and margins[0] == 0
    for i, x in enumerate(h.tolist()):
        logits = [sum(a * b for a, b in zip(x, row, strict=True)) for row in w.tolist()]
        peak, second = sorted(logits, reverse=True)[:2]
        assert ids[i].item() == logits.index(peak)
        assert margins[i].item() == peak - second
        expected = -math.log(math.fsum(math.exp(v - peak) for v in logits))
        assert scores[i].item() == pytest.approx(expected, abs=1e-11)


def fixture():
    weight = torch.eye(32, dtype=torch.bfloat16)
    hidden = {}
    expected = {}
    for n, (name, (_, prompt)) in enumerate(history.CASES.items()):
        ids = [3 + (i + n) % 29 for i in range(64)]
        h = weight[[0] * (len(prompt) - 1) + ids]
        h[-1] *= 0.5
        hidden[name] = h
        expected[name] = dict(
            tokens=ids, scores=[-math.log1p(31 * math.exp(-a)) for a in [1.0] * 63 + [0.5]], finish="length"
        )
    return hidden, weight, expected


def test_all_320_decisions_and_final_score_drift():
    hidden, w, expected = fixture()
    expected["english"]["scores"][63] += 0.099
    stats = history.audit(hidden, w, expected)
    assert stats["english"]["largest_error_decision"] == 64
    assert stats["english"]["suffix_max_nat"] == pytest.approx(0.099)
    assert all(s["closest_decision"] == 64 and s["minimum_margin"] == 0.5 for s in stats.values())
    expected["english"]["scores"][63] += 0.002
    with pytest.raises(ValueError, match="Score mismatch"):
        history.audit(hidden, w, expected)


@pytest.mark.parametrize("damage", ["missing", "short", "nan", "winner", "precision"])
def test_changed_long_history(damage):
    hidden, w, expected = fixture()
    match damage:
        case "missing":
            del hidden["json"]
        case "short":
            hidden["json"] = hidden["json"][:-1]
        case "nan":
            w[-1, 0] = torch.nan
        case "winner":
            hidden["json"][-1] = w[3]
        case "precision":
            hidden["code"] = hidden["code"].float()
    with pytest.raises(ValueError):
        history.audit(hidden, w, expected)


def trace():
    rows = []
    for n in [5] + [1] * 63:
        for layer, kind, moe in history.layout.layers():
            row = dict(layer=layer, residual=["a" * 64] * n, routes=[list(range(10))] * n if moe else [])
            if kind == "M":
                row.update(conv="b" * 64, memory="c" * 64)
            if kind == "*":
                row.update(kv="d" * 64, keys="e" * 64, scales="f" * 64)
            rows.append(row)
    return rows


def test_isolate_router_from_later_state_drift_without_leaking_ids():
    left = trace()
    right = trace()
    assert history.first_change(left, right, 5) is None
    right[-1]["residual"] = ["0" * 64]
    right[38 * 44]["memory"] = "a" * 64
    assert history.first_change(left, right, 5) == dict(decision=39, layer=0, fields=["memory"])
    row = next(row for row in right[8 * 44 :] if row["routes"])
    row["routes"][0].reverse()
    assert history.first_change(left, right, 5) == dict(decision=9, layer=row["layer"], fields=["routes"])
    right[-1]["residual"] = ["x"]
    with pytest.raises(ValueError, match="Invalid"):
        history.first_change(left, right, 5)
    with pytest.raises(ValueError, match="Incomplete"):
        history.first_change(left[:-1], left[:-1], 5)


@pytest.mark.parametrize("tile", [1, 2, 3])
def test_log_partition_survives_large_common_offset(tile):
    h = torch.tensor([[2**40]], dtype=torch.bfloat16)
    w = torch.tensor([[2**40], [-1], [2**40]], dtype=torch.bfloat16)
    ids, scores, margins = history.project(h, w, tile=tile)
    assert ids.item() == 0
    assert scores.item() == pytest.approx(-math.log(2))
    assert margins.item() == 0


def test_recompute_clean_passes_and_trace_against_public_kit(tmp_path):
    from vllm_cdna2.io import digest, save, sha

    _, expected = history.mtp_replay.locked(history.Path("tests/fixtures/nano-4k"))
    identity = "a" * 64
    traces = {}
    for name, row in expected.items():
        path = tmp_path / f"states-{name}.json"
        save(path, [])
        traces[name] = sha(path)
        for tag in ("trace", "long-0", "long-1"):
            save(tmp_path / f"{tag}-{name}.json", row)
    signature = digest({n: [r["tokens"], r["scores"], r["finish"]] for n, r in expected.items()})
    clean = dict(digest=signature, errors={name: 0.0 for name in expected})
    result = dict(
        stage="complete", arm="target-1", settings={}, identity=identity, traces=traces, passes=[clean] * 2
    )
    path = tmp_path / "result.json"
    save(path, result)
    assert set(history.checked_control(tmp_path, identity, expected)) == set(expected)
    for field, bad in (("digest", "b" * 64), ("errors", {n: False for n in expected})):
        save(path, dict(result, passes=[{**clean, field: bad}] * 2))
        with pytest.raises(ValueError, match="Inconsistent"):
            history.checked_control(tmp_path, identity, expected)
    save(path, result)
    for tag in ("trace", "long-0", "long-1"):
        p = tmp_path / f"{tag}-english.json"
        save(p, dict(expected["english"], scores=[True] * 64))
        with pytest.raises(ValueError, match="Invalid serial"):
            history.checked_control(tmp_path, identity, expected)
        save(p, expected["english"])
    other = tmp_path / "duplicate"
    other.mkdir()
    (other / "result.json").hardlink_to(path)
    with pytest.raises(ValueError, match="distinct"):
        history.traces(tmp_path, other, identity)
