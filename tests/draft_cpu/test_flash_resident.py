import os
from contextlib import closing

import pytest
import torch

from vllm_cdna2.io import sha
from vllm_cdna2.models.mistral5_flash import resident as r


def test_rank_bytes():
    w = {
        "layers.0.gate.weight": torch.randn(4, 8),
        "output.weight": torch.randn(16, 8).bfloat16(),
        "layers.0.shared_experts.w1.weight": torch.randn(16, 8).bfloat16(),
        "layers.0.ffn.ffn.w2.weight": torch.randn(8, 16).bfloat16(),
    }
    for i in (1, 0):
        for part, shape in ((1, (16, 16)), (2, (2, 128))):
            key = f"mtp_layers.0.experts.{i}.w{part}.weight"
            w[key] = torch.randint(256, shape, dtype=torch.uint8)
            w[key + "_scale"] = torch.randint(255, (shape[0], shape[1] // 16), dtype=torch.uint8)
    ranks = [r.stream(w.items(), i, "cpu", verify=True, experts=2)[0] for i in range(8)]
    for name, value in w.items():
        if ".experts." in name:
            prefix, rest = name.split(".experts.")
            index, suffix = rest.split(".", 1)
            parts = [rank[prefix + ".experts." + suffix][int(index)] for rank in ranks]
        else:
            parts = [rank[name] for rank in ranks]
        assert all(t.is_contiguous() for t in parts)
        if "gate" in name:
            assert all(torch.equal(value, t) for t in parts)
        else:
            assert torch.equal(value, torch.cat(parts, dim=int(".w2." in name)))


def test_invalid_layout():
    key = "layers.0.experts.0.w2.weight"
    raw = torch.zeros(2, 128, dtype=torch.uint8)
    for rank in (-1, 8, True):
        with pytest.raises(ValueError):
            r.select(key, raw, rank)
    with pytest.raises(ValueError, match="packed"):
        r.select(key, raw[:, :64], 0)
    with pytest.raises(ValueError, match="Incomplete"):
        r.stream([(key, raw)], 0, "cpu")
    with pytest.raises(ValueError, match="Duplicate"):
        r.stream([(key, raw)] * 2, 0, "cpu")
    with pytest.raises(ValueError, match="Reserved"):
        r.stream([(key + "_scale", raw.fill_(255))], 0, "cpu")


@pytest.fixture
def shard(tmp_path):
    path = tmp_path / "weights"
    path.write_bytes(b"x" + bytes(range(8)))
    meta = dict(size=9, sha256=sha(path), header_bytes=1)
    entries = {"gate": dict(dtype="BF16", data_offsets=(0, 8), shape=[2, 2])}
    return path, meta, entries


def test_locked_mapping_and_replacement(shard):
    path, meta, entries = shard
    stamp = r.verify_file(path, meta)
    with stamp.handle:
        tensor = dict(r.mapped(path, meta, entries, stamp))["gate"]
        assert tensor.dtype == torch.bfloat16 and tensor.shape == (2, 2)
        assert tensor.view(torch.uint8).flatten().tolist() == list(range(8))
        # Create both files concurrently so inode reuse and timestamp resolution cannot affect this test.
        replacement = path.with_name("replacement")
        replacement.write_bytes(b"x" * 9)
        if os.name != "nt":  # Windows disallows replacing an open file.
            replacement = replacement.replace(path)
        with pytest.raises(ValueError, match="Changed"):
            r.verify_file(replacement, meta)
        with pytest.raises(ValueError, match="Changed"):
            list(r.mapped(replacement, meta, entries, stamp))


def test_colliding_metadata_never_maps_replacement(shard, monkeypatch):
    path, meta, entries = shard
    replacement = path.with_name("replacement")
    replacement.write_bytes(b"x" * 9)
    stamp = r.verify_file(path, meta)
    with stamp.handle:
        monkeypatch.setattr(r, "identity", lambda stat: stamp.stamp)
        tensor = dict(r.mapped(replacement, meta, entries, stamp))["gate"]
        assert tensor.view(torch.uint8).flatten().tolist() == list(range(8))


def test_aligned_view_keeps_private_mapping_alive(tmp_path):
    path = tmp_path / "weights"
    path.write_bytes(bytes(range(12)))
    meta = dict(size=12, sha256=sha(path), header_bytes=4)
    entries = {"gate": dict(dtype="F32", data_offsets=(0, 8), shape=[2])}
    stamp = r.verify_file(path, meta)
    with stamp.handle:
        tensor = dict(r.mapped(path, meta, entries, stamp))["gate"]
    assert tensor.view(torch.uint8).tolist() == list(range(4, 12))
    tensor.zero_()
    assert path.read_bytes() == bytes(range(12))


def check_worker(rank, checkpoint):
    with closing(checkpoint):
        gate = checkpoint.load(rank, "cpu", verify=True)["gate"]
        assert gate.view(torch.uint8).flatten().tolist() == list(range(8))


def test_checkpoint_spawn_and_cleanup(shard, monkeypatch):
    path, meta, entries = shard
    monkeypatch.setattr(r, "inventory", lambda root: ({path.name: (meta, entries)}, 1, 8))
    with closing(r.Checkpoint(path.parent)) as checkpoint:
        torch.multiprocessing.spawn(check_worker, (checkpoint,), nprocs=1)
        gate = checkpoint.load(7, "cpu", verify=True)["gate"]
        assert gate.view(torch.uint8).flatten().tolist() == list(range(8))
    assert checkpoint.stamps[path.name].handle.closed


def test_inventory_rechecks_header_bytes(tmp_path, monkeypatch):
    path = tmp_path / "weights.header"
    path.write_bytes(bytes(8) + b"{}")
    lock = {"shards": {"weights": {"header_sha256": sha(path)}}}
    monkeypatch.setattr(r.model, "fixture", lambda name: ({}, lock))
    monkeypatch.setattr(r.model, "stage", lambda *args: None)

    def audit(*args):
        path.write_bytes(bytes(8) + b"[]")
        return dict(routed_bytes=0, vocabulary_and_ffn_bytes=0, tensor_bytes=0, tensors=0)

    monkeypatch.setattr(r.model, "audit", audit)
    with pytest.raises(ValueError, match="Header mismatch"):
        r.inventory(tmp_path)
