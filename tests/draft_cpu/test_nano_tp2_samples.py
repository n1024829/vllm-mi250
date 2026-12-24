import hashlib
import json

import torch
from safetensors.torch import save_file

from scripts.nano_tp2_eager import checkpoint_samples, sample_halves, update_sample
from vllm_cdna2.models.mistral5_nano import layout


def test_packed_sample_axes_and_noncontiguous_w2():
    left = torch.full((2048, 8), 17, dtype=torch.uint8)
    right = torch.full_like(left, 29)
    for part, axis in ((1, 0), (2, 1)):
        packed = torch.cat([left, right], dim=axis)
        halves = sample_halves(packed, part)
        for half, expected in zip(halves, (left, right), strict=True):
            assert torch.equal(half, expected)
            digest = hashlib.sha256()
            update_sample(digest, half)
            assert digest.digest() == hashlib.sha256(expected.numpy().tobytes()).digest()


def test_checkpoint_samples_read_scales_and_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(layout, "layers", lambda: [(0, "-", False), (1, "*", True)])
    index = {}
    expected = [hashlib.sha256(), hashlib.sha256()]
    for part in (1, 2):
        name = f"consolidated-{part:05d}-of-00004.safetensors"
        tensors = {}
        for offset, suffix in enumerate(("weight", "weight_scale")):
            key = f"layers.1.experts.0.w{part}.{suffix}"
            halves = []
            for rank in (0, 1):
                value = 10 * part + 2 * offset + rank
                halves.append(torch.full((2048, 4), value, dtype=torch.uint8))
                expected[rank].update(bytes([value]) * 8192)
            tensors[key] = torch.cat(halves, dim=part - 1)
            index[key] = name
        save_file(tensors, str(tmp_path / name))
    (tmp_path / "consolidated.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    records = [(rank, 1, digest.digest()) for rank, digest in enumerate(expected)]
    assert checkpoint_samples(tmp_path) == records


def test_row_w2_preserves_complete_dot_products():
    for width in (2048, 128):
        packed = torch.arange(768 * width, dtype=torch.int64).view(768, width)
        halves = sample_halves(packed, 2, row_w2=True)
        assert all(t.shape == (384, width) for t in halves)
        assert torch.equal(torch.cat(halves), packed)
