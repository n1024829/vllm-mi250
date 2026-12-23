"""Per-target switches and fixed-size sorting without a GPU runtime."""

from collections import Counter

import pytest
import torch

from vllm_cdna2.models.mistral5_nano.candidate import Ordered, expert_options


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


def test_projector_switches_conflict():
    from vllm_cdna2.models.mistral5_nano.ordered_mx import projector

    with pytest.raises(ValueError, match="conflicts with Petit"):
        projector(experts=True, four=True, tiles=(32, 32), expert_tile=8)
    with pytest.raises(ValueError, match="conflicts with Petit"):
        projector(experts=True, four=True, tiles=(32, 32), single=(16, 8), expert_tile=32)
    with pytest.raises(ValueError, match="four-way"):
        projector(experts=True, four=False, expert_tile=8)
    with pytest.raises(ValueError, match="four-way"):
        projector(experts=True, four=False, reuse=True)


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
