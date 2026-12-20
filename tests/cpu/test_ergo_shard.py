"""Offline transfer budget, resume and provenance checks using small substitutes."""

import hashlib

import pytest

from vllm_cdna2.models.ergo import ergo_shard as shard
from vllm_cdna2.models.ergo import ergo_slice


def test_pinned_layer_byte_ranges():
    entries = shard.tensors()
    assert len(entries) == 10
    assert sum(t["tensor_bytes"] for t in entries) == 9_407_857_664
    spec, _ = ergo_slice.locked()
    work = list(shard.gaps(shard.SIZE, spec["ranges"]))
    assert sum(b - a for a, b in work) == 9_152_955_400
    assert all(0 < b - a <= shard.MAX_HEADER for a, b in work)
    combined = sorted(work + [(r["start"], r["end_exclusive"]) for r in spec["ranges"]])
    assert combined[0][0] == 0 and combined[-1][1] == shard.SIZE
    assert all(a[1] == b[0] for a, b in zip(combined, combined[1:]))
    with pytest.raises(ValueError, match="cached interval"):
        list(shard.gaps(10, [dict(start=4, end_exclusive=11)]))


def test_retry_rehashes_partial_file_and_obeys_cap(tmp_path, monkeypatch):
    raw = b"abcdefghijklmnop"
    spec = dict(revision=shard.REVISION, file=shard.FILE, file_bytes=len(raw), ranges=[])
    monkeypatch.setattr(ergo_slice, "locked", lambda: (spec, {}))
    monkeypatch.setattr(shard, "MAX_HEADER", 4)
    monkeypatch.setattr(shard, "SIZE", len(raw))
    monkeypatch.setattr(shard, "verify", lambda p: p.read_bytes() == raw or pytest.fail("bad shard"))
    calls = []

    def receive(url, start, end, total, budget):
        calls.append(start)
        budget.reserve(end - start + 1)
        if start == 8 and calls.count(start) == 1:
            raise OSError("Offline test interruption")
        return raw[start : end + 1]

    monkeypatch.setattr(shard, "read_range", receive)
    with pytest.raises(ValueError, match="Need 16"):
        shard.fetch(tmp_path, 15)
    assert not calls
    with pytest.raises(ValueError, match="interruption"):
        shard.fetch(tmp_path, 16)
    assert not (tmp_path / shard.FILE).exists()
    with (tmp_path / (shard.FILE + ".partial")).open("r+b") as f:
        f.write(b"XXXX")
    with pytest.raises(ValueError, match="Need 8"):
        shard.fetch(tmp_path, 4)
    assert shard.fetch(tmp_path, 8) == 8
    assert sorted(calls) == [0, 0, 4, 8, 8, 12]
    assert shard.fetch(tmp_path, 0) == 0


def test_verify_refuses_wrong_lfs_hash_even_at_right_size(tmp_path, monkeypatch):
    file = tmp_path / shard.FILE
    file.write_bytes(b"corrupt")
    monkeypatch.setattr(shard, "SIZE", 7)
    monkeypatch.setattr(shard, "SHA256", hashlib.sha256(b"correct").hexdigest())
    with pytest.raises(ValueError, match="LFS SHA-256"):
        shard.verify(file)
