"""Check the real-weight sample plan offline. No checkpoint or network required."""

import hashlib

import pytest

from vllm_cdna2.io import digest
from vllm_cdna2.models.ergo import ergo_slice as sample
from vllm_cdna2.samples import Budget


def test_layer_one_plan_matches_sparse_probe_and_wide_offsets():
    spec, hashes = sample.locked()
    assert spec["experts"] == [56, 141, 160, 168, 212, 231, 237, 252]
    rows = spec["ranges"]
    assert len(rows) == len(hashes) == 45
    assert sum(r["size"] for r in rows) == 558_138_368
    assert all(a["end_exclusive"] <= b["start"] for a, b in zip(rows, rows[1:]))
    assert all(len(bytes.fromhex(value)) == 32 for value in hashes.values())
    assert all(r["end_exclusive"] - r["start"] == r["size"] for r in rows)
    up = next(r for r in rows if sample.filename(r) == "up_proj.252.bin")
    assert up["start"] == 5_147_527_176 + 252 * (16 << 20)
    assert up["end_exclusive"] <= spec["file_bytes"]
    assert len({digest(r) for r in rows}) == 45


def test_changed_plan_rejected(monkeypatch):
    spec = sample.plan()
    spec["ranges"][0]["start"] += 1
    monkeypatch.setattr(sample, "plan", lambda: spec)
    with pytest.raises(ValueError, match="Changed"):
        sample.locked()


def test_download_splits_only_inside_range(monkeypatch):
    spec = sample.plan()
    row = spec["ranges"][-1]
    calls = []

    def receive(url, start, end, size, budget):
        assert spec["revision"] in url and size == spec["file_bytes"]
        budget.reserve(end - start + 1)
        calls.append((start, end))
        return bytes(end - start + 1)

    monkeypatch.setattr(sample, "read_range", receive)
    monkeypatch.setattr(sample, "MAX_HEADER", 5)
    row = dict(row, size=12, end_exclusive=row["start"] + 12)
    assert sample.download(spec, row, Budget(12)) == bytes(12)
    start = row["start"]
    assert calls == [(start, start + 4), (start + 5, start + 9), (start + 10, start + 11)]


def test_offline_default_budget_resume_and_corrupt_byte(tmp_path, monkeypatch):
    def unexpected(*args):
        pytest.fail("Network access was not expected")

    monkeypatch.setattr(sample, "download", unexpected)
    with pytest.raises(ValueError, match="Missing"):
        sample.prepare(tmp_path)
    with pytest.raises(ValueError, match="558138368"):
        sample.prepare(tmp_path, sample.TOTAL - 1)
    row = dict(tensor=sample.PREFIX + "router_bias", expert=None, size=4)
    path = tmp_path / "router_bias.bin"
    hashes = {path.name: hashlib.sha256(b"good").hexdigest()}
    monkeypatch.setattr(sample, "locked", lambda: ({"ranges": [row]}, hashes))
    monkeypatch.setattr(sample, "download", lambda *args: b"oops")
    with pytest.raises(ValueError, match="SHA-256"):
        sample.prepare(tmp_path, 4)
    assert not path.exists()
    monkeypatch.setattr(sample, "download", lambda *args: b"good")
    assert sample.prepare(tmp_path, 4) == 4
    monkeypatch.setattr(sample, "download", unexpected)
    assert sample.prepare(tmp_path, 0) == sample.prepare(tmp_path) == 0
    path.write_bytes(b"goof")
    with pytest.raises(ValueError, match="SHA-256"):
        sample.prepare(tmp_path, 4)
    assert path.read_bytes() == b"goof"
