"""No download or checkpoint required for the Tiny Ergo unit tests."""

import pytest
import torch

from vllm_cdna2.io import save, sha
from vllm_cdna2.models.ergo import tiny_ergo as tiny
from vllm_cdna2.models.ergo.tiny_ergo_checks import compare
from vllm_cdna2.models.ergo.tiny_ergo_reference import attention, route
from vllm_cdna2.models.ergo.tiny_ergo_replay import reference


def test_all_nibbles_scale_boundaries_and_expert_axes():
    # Each half-row changes scale. Distinct high/low nibbles catch reversed packing.
    packed = torch.arange(256, dtype=torch.uint8).reshape(2, 4, 32)
    scales = torch.arange(119, 135, dtype=torch.uint8).reshape(2, 4, 2)
    values = tiny.unpack(packed, scales)
    assert values.shape == (2, 4, 64)
    assert torch.equal(values, tiny.scalar_bank(packed, scales))
    assert values[0, 0, 2] == 0.5 * 2**-8
    assert values[0, 0, 33] == 0.5 * 2**-7
    scales[0, 0, 0] = 255
    with pytest.raises(ValueError, match="scales"):
        tiny.unpack(packed, scales)
    with pytest.raises(ValueError, match="scales"):
        tiny.unpack(packed, scales[..., :1])
    with pytest.raises(ValueError, match="scales"):
        tiny.unpack(packed.float(), scales)


def test_same_size_corruption_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(tiny, "LOCK", {"files": {"config.json": tiny.LOCK["files"]["config.json"]}})
    (tmp_path / "config.json").write_bytes(b" " * 1056)
    with pytest.raises(ValueError, match="config.json"):
        tiny.verify(tmp_path)


def test_replay_rejects_changed_tensor_file(tmp_path):
    from safetensors.torch import save_file

    data = tmp_path / "reference.safetensors"
    save_file({"test": torch.arange(2)}, str(data))
    save(
        tmp_path / "manifest.json",
        dict(checkpoint=tiny.LOCK, verdict="passed", device="cpu", reference_sha256=sha(data)),
    )
    assert reference(tmp_path)["test"].tolist() == [0, 1]
    save_file({"test": torch.arange(2) + 1}, str(data))
    with pytest.raises(ValueError, match="unverified"):
        reference(tmp_path)


def test_bias_changes_selection_only():
    scores = torch.arange(256).float().reshape(1, 256) / 100
    bias = torch.zeros(256)
    bias[0] = 1
    ids, gamma = route(scores, bias)
    assert ids.tolist() == [[0, *range(249, 256)]]
    original = scores.sigmoid().gather(1, ids)
    assert torch.equal(gamma, (original / original.sum() * 8**0.5).bfloat16().float())


def test_oldest_value_drops_only_on_local_layers():
    # Zero Q/K gives a uniform distribution. Only the first token has a nonzero V.
    x = torch.zeros(513, 128, dtype=torch.bfloat16)
    x[0, 0] = 1
    qkv = torch.zeros(1024, 128, dtype=x.dtype)
    qkv[768, 0] = 1
    w = {
        "attention.wqkv.weight": qkv,
        "attention.wo.weight": torch.eye(128, 512, dtype=x.dtype),
        "attention.q_norm.weight": torch.ones(64),
        "attention.k_norm.weight": torch.ones(64),
    }
    local, global_ = attention(x, w, True), attention(x, w, False)
    assert local[0, 0] == 1
    assert local[511, 0] == 1 / 512
    assert local[512, 0] == 0
    assert global_[512, 0] > 0


def test_invalid_comparisons_fail_closed():
    values = torch.zeros(1, 2)
    with pytest.raises(ValueError, match="mismatch"):
        compare("x", values, torch.full_like(values, torch.nan))
    with pytest.raises(ValueError, match="layout"):
        compare("x", values, values.T)
    with pytest.raises(ValueError, match="greedy"):
        compare("test.logits", values, torch.tensor([[0.0, 1e-7]]), 2e-6)
