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


def test_locked_mapping_and_replacement(tmp_path):
    path = tmp_path / "weights"
    path.write_bytes(b"x" + bytes(range(8)))
    meta = dict(size=9, sha256=sha(path), header_bytes=1)
    entries = {"gate": dict(dtype="BF16", data_offsets=(0, 8), shape=[2, 2])}
    stamp = r.verify_file(path, meta)
    tensor = dict(r.mapped(path, meta, entries, stamp))["gate"]
    assert tensor.dtype == torch.bfloat16 and tensor.shape == (2, 2)
    assert tensor.view(torch.uint8).flatten().tolist() == list(range(8))
    path.unlink()
    path.write_bytes(b"x" * 9)
    with pytest.raises(ValueError, match="Changed"):
        r.verify_file(path, meta)
    with pytest.raises(ValueError, match="Changed"):
        list(r.mapped(path, meta, entries, stamp))
