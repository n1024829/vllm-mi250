"""Per-target switches and fixed-size sorting without a GPU runtime."""

from collections import Counter

import pytest
import torch

from vllm_cdna2.models.mistral5_nano.candidate import Ordered, expert_layout, expert_options


def test_switches(monkeypatch):
    tile = "VLLM_CDNA2_NANO_EXPERT_TILE"
    reuse = "VLLM_CDNA2_NANO_EXPERT_REUSE"
    monkeypatch.delenv(tile, raising=False)
    monkeypatch.delenv(reuse, raising=False)
    assert expert_options() == (16, False)
    monkeypatch.setenv(tile, "8")
    assert expert_options() == (8, False)
    monkeypatch.setenv(reuse, "1")
    assert expert_options() == (8, True)
    monkeypatch.setenv(tile, "64")
    with pytest.raises(ValueError):
        expert_options()
    monkeypatch.setenv(tile, "32")
    monkeypatch.setenv(reuse, "yes")
    with pytest.raises(ValueError):
        expert_options()


@pytest.mark.parametrize("rows", [1, 2, 4, 16, 17, 504, 512])
def test_replay_refreshes_slots(rows):
    target = object.__new__(Ordered)
    target.expert_dispatch = Counter()
    target.expert_reuse = False
    ids = torch.arange(10 * rows, dtype=torch.int32).reshape(rows, 10) % 512
    assert target.expert_routes(ids) is None
    target.expert_reuse = True
    for _ in range(2):
        ids.copy_(ids.flip(0, 1))
        routes = target.expert_routes(ids)
        if rows <= 16:
            assert routes is None and not target.expert_dispatch
            continue
        owners, slots = routes
        assert owners.dtype == torch.int32 and slots.dtype == torch.int64
        assert torch.equal(owners, ids.flatten()[slots])
        assert torch.equal(slots.sort().values, torch.arange(ids.numel()))
        assert (owners[1:] >= owners[:-1]).all()
    assert target.expert_dispatch["sort"] == 2 * int(rows > 16)


def test_expert_layout_validation(monkeypatch):
    keys = (
        "VLLM_CDNA2_NANO_EXPERT_TILE",
        "VLLM_CDNA2_NANO_EXPERT_REUSE",
        "VLLM_CDNA2_NANO_PETIT_W1",
        "VLLM_CDNA2_NANO_PETIT_W2",
        "VLLM_CDNA2_NANO_SINGLE",
    )
    for key in keys:
        monkeypatch.delenv(key, raising=False)
    assert expert_layout((0, 0)) == (16, False, None)
    monkeypatch.setenv("VLLM_CDNA2_NANO_EXPERT_TILE", "8")
    with pytest.raises(ValueError, match="conflicts with Petit"):
        expert_layout((32, 32))
    monkeypatch.setenv("VLLM_CDNA2_NANO_SINGLE", "32/8")
    with pytest.raises(ValueError, match="conflicts with Petit"):
        expert_layout((32, 32))
    with pytest.raises(ValueError, match="requires W1/W2"):
        expert_layout((0, 0))
    monkeypatch.setenv("VLLM_CDNA2_NANO_EXPERT_TILE", "16")
    assert expert_layout((32, 32)) == (16, False, (32, 8))
    with pytest.raises(ValueError, match="requires W1/W2"):
        expert_layout((0, 0))


def test_qualification_fixtures_and_dispatch():
    from types import SimpleNamespace

    from scripts import nano_expert_qualification as qualification

    expected_matches = {
        "decode8": 0,
        "decode32": 0,
        "repeat17": 80,
        "repeat512": 2560,
        "skew32": 80,
        "disjoint17": 0,
        "tail504": 2437,
    }
    assert expected_matches == qualification.EXPECTED_MATCHES
    for case in ("decode8", "decode32", "repeat17", "skew32", "disjoint17", "repeat512", "tail504"):
        ids = qualification.route_ids(torch, case)
        owners = ids.flatten().sort().values
        assert int((owners[::2] == owners[1::2]).sum()) == expected_matches[case]
        assert ids.min() >= 0 and ids.max() < 170

    class Target:
        expert_dispatch = Counter({"pairs": 2, "sort": 1})

    data = SimpleNamespace(ids=torch.zeros((17, 10), dtype=torch.int32))
    assert qualification.evidence(Target(), data, 16, True, 1) == {"pairs": 2, "sort": 1}
    Target.expert_dispatch = Counter({"tile8": 2})
    decode = SimpleNamespace(ids=torch.zeros((1, 10), dtype=torch.int32))
    assert qualification.evidence(Target(), decode, 8, True, 1) == {"tile8": 2}
