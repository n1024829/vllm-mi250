import pytest
import torch

from vllm_cdna2.models.mistral5_flash.attention_tp8 import compare, local, split


def test_attention_partition():
    q = torch.empty((8192, 5632), device="meta", dtype=torch.bfloat16)
    t = {"attention.wq.weight": q, "attention.wo.weight": q.T, "other": object()}
    for rank in range(8):
        out = split(t, rank)
        assert out["attention.wq.weight"].shape == (1024, 5632)
        assert out["attention.wo.weight"].shape == (5632, 1024)
        assert out["other"] is t["other"]
    for rank in (-1, 8, True):
        with pytest.raises(ValueError):
            split(t, rank)
    with pytest.raises(ValueError):
        split(t | {"attention.wq.weight": q.T}, 0)


def test_attention_slices_and_residual():
    q = torch.arange(32 * 256).reshape(32, 256)
    control = (q, torch.ones(1, 512), torch.ones(1, 128), q + 1, torch.ones(1, 3, 16))
    for rank in range(8):
        trial = local(control, rank)
        assert compare(trial, control, rank)["changed"] == 0
        assert torch.equal(trial[0], q[4 * rank : 4 * rank + 4])
        for i in range(5):
            wrong = list(trial)
            wrong[i] = wrong[i] + 1
            with pytest.raises(ValueError):
                compare(wrong, control, rank)
