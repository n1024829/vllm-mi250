"""Mistral sample and projection contracts, with no network or torch."""
import hashlib
import tarfile

import pytest

from cdna2 import ml4, packed
from cdna2.models import models
from scripts.ml4_bundle import build


def test_source_handoff(tmp_path):
    first, second = (tmp_path/name for name in ("first.tar.gz", "second.tar.gz"))
    build(first)
    build(second)
    assert first.read_bytes() == second.read_bytes()
    digest = hashlib.sha256(first.read_bytes()).hexdigest()
    assert (tmp_path/"first.tar.gz.sha256").read_text().strip() == digest + "  first.tar.gz"
    with pytest.raises(FileExistsError):
        build(first)
    with tarfile.open(first) as archive:
        names = set(archive.getnames())
        for member in archive:
            assert member.isfile() and member.name.startswith("ml4-mi210/")
            assert member.name.endswith((".py", ".sh", ".json", ".txt", ".md"))
        for path in ("scripts/ml4-mi210.sh", "scripts/runtime.sh", "cdna2/ml4_probe.py",
                     "cdna2/quark.py", "cdna2/quark_ops.py", "cdna2/data/ml4-mxfp4.lock.json",
                     "cdna2/packed_ops.py"):
            assert "ml4-mi210/" + path in names
        assert not any("modelopt" in name or "ml4-calibration" in name for name in names)
        assert "ml4-mi210/cdna2/data/ml4.lock.json" not in names


def test_mistral_component_scope():
    assert ml4.MODEL == "amd/Mistral-Large-4-1T-A52B-Quark-MXFP4"
    plan = list(ml4.plan())
    assert len(plan) == 24
    assert sum(e["length"] for _, e, _, _ in plan) == 1_253_376
    for name, e, url, size in plan:
        assert ml4.MODEL in url and models()[ml4.MODEL]["revision"] in url
        assert len(bytes.fromhex(e["sha256"])) == 32
        assert e["offset"] + e["length"] <= size
        assert e["length"] in (6144, 98304)
    shapes = list(ml4.shapes())
    assert [(t, name, p.n, p.k, p.repeat) for t, name, p in shapes] == [
        (1, "w13", 12288, 6144, 4), (1, "w2", 6144, 6144, 1),
        (16, "w13", 768, 6144, 4), (16, "w2", 6144, 384, 1)]
    for _, _, p in shapes:
        assert p.group == 32 and p.pack == 2
        assert p.schedule()["FMT"] == "quark_mxfp4"
        assert p.schedule()["VARIANT"] == "lookup"
        assert p.schedule("packed")["VARIANT"] == "packed"
        assert p.schedule("packed")["BK"] == 128
        assert p.schedule("packed", aligned=False)["VARIANT"] == "direct"
    tail = packed.Projection("quark_mxfp4", 3, 45, 96, 4)
    assert tail.schedule()["VARIANT"] == "direct"
    assert tail.schedule("packed")["VARIANT"] == "direct"
    with pytest.raises(ValueError, match="Unsupported"):
        packed.Projection("modelopt_nvfp4", 3, 32, 128, 1)


def test_reject_before_fetch(tmp_path, monkeypatch):
    monkeypatch.setattr(ml4, "read_range", lambda *a: pytest.fail("unexpected read"))
    with pytest.raises(ValueError, match="budget"):
        ml4.fetch(tmp_path, ml4.TOTAL-1)
    (tmp_path/(next(ml4.plan())[0]+".bin")).write_bytes(b"bad")
    with pytest.raises(ValueError, match="SHA"):
        ml4.fetch(tmp_path, ml4.TOTAL)


def test_replay_lock(tmp_path, monkeypatch):
    data = b"test"
    record = dict(length=4, offset=900, sha256=hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(ml4, "plan", lambda: iter([("sample", record, "unused", 1000)]))
    calls = []

    def mock(url, first, last, size, budget):
        calls.append((first, last, size, budget.remaining))
        return data

    monkeypatch.setattr(ml4, "read_range", mock)
    ml4.fetch(tmp_path, ml4.TOTAL)
    ml4.fetch(tmp_path, ml4.TOTAL)
    assert calls == [(900, 903, 1000, ml4.TOTAL)]
    with pytest.raises(ValueError, match="SHA"):
        ml4.verify(data[::-1], record)
