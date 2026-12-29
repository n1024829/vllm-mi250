import pytest
import torch

from vllm_cdna2.models.mistral5_flash.rccl_graphs import SIZE, check_sums


def test_collective_checks_each_branch_and_slot():
    expected = torch.ones(SIZE)
    assert check_sums(expected, expected)["shared"]["changed"] == 0
    for index in (0, -1):
        changed = expected.clone()
        changed[index] += 0.001
        with pytest.raises(ValueError, match="collective mismatch"):
            check_sums(changed, expected)
    for bad in (expected[:-1], expected.bfloat16(), expected * float("inf")):
        with pytest.raises(ValueError):
            check_sums(bad, expected)


def test_release_captures_before_communicator(monkeypatch):
    from types import SimpleNamespace

    from vllm_cdna2.models.mistral5_flash import rccl_graphs

    calls = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: calls.append("sync"))
    monkeypatch.setattr(rccl_graphs.dist, "destroy_process_group", lambda: calls.append("close"))

    def captured(index):
        return SimpleNamespace(graph=SimpleNamespace(reset=lambda: calls.append(index)))

    rccl_graphs.shutdown(1, [captured(1), captured(2)])
    assert calls == ["sync", 2, 1, "close"]
