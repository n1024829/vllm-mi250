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


@pytest.mark.parametrize("tile", [1, 2, 3])
def test_log_partition_survives_large_common_offset(tile):
    h = torch.tensor([[2**40]], dtype=torch.bfloat16)
    w = torch.tensor([[2**40], [-1], [2**40]], dtype=torch.bfloat16)
    ids, scores, margins = history.project(h, w, tile=tile)
    assert ids.item() == 0
    assert scores.item() == pytest.approx(-math.log(2))
    assert margins.item() == 0


def test_capture_owns_rows_and_checks_positions():
    from types import SimpleNamespace as NS

    hidden = torch.zeros(2, 4, dtype=torch.bfloat16)

    def forward(ids, pos):
        hidden.fill_(len(ids))
        return hidden[: len(ids)]

    target = NS(tp=1, decode_graph=NS(rows=1), forward=forward)
    ref = dict(tokens=[6, 8], finish="length")

    def request(end):
        target.forward(input_ids=torch.tensor([1, 5]), positions=torch.tensor([0, 1]))
        target.forward(torch.tensor([6]), torch.tensor([end]))
        return ref

    _, h = history.capture_target(target, lambda: request(2), [1, 5], ref)
    assert h[:, 0].tolist() == [2, 2, 1] and target.forward is forward
    with pytest.raises(ValueError, match="history"):
        history.capture_target(target, lambda: request(1), [1, 5], ref)
    assert target.forward is forward
