"""Mistral sample and projection contracts, with no network or torch."""
import hashlib
import struct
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
                     "cdna2/packed_ops.py", "cdna2/modelopt.py", "cdna2/data/ml4.lock.json"):
            assert "ml4-mi210/" + path in names


def test_default_is_amd():
    assert ml4.MODEL == "amd/Mistral-Large-4-1T-A52B-Quark-MXFP4"
    assert ml4.MODELS[ml4.DEFAULT] == ml4.MODEL
    assert list(ml4.plan()) == list(ml4.plan("mxfp4"))
    assert list(ml4.shapes()) == list(ml4.shapes("mxfp4"))
    assert {n for n, *_ in ml4.plan()} == {n for n, *_ in ml4.plan("nvfp4") if not n.endswith(".scalars")}


@pytest.mark.parametrize("fmt", ["mxfp4", "nvfp4"])
def test_mistral_component_scope(fmt):
    nv = fmt == "nvfp4"
    plan = list(ml4.plan(fmt))
    assert len(plan) == (26 if nv else 24)
    assert sum(e["length"] for _, e, _, _ in plan) == (1_333_248 if nv else 1_253_376)
    for name, e, url, size in plan:
        assert ml4.MODELS[fmt] in url and models()[ml4.MODELS[fmt]]["revision"] in url
        assert len(bytes.fromhex(e["sha256"])) == 32
        assert e["offset"] + e["length"] <= size
        assert e["length"] in ((3072, 12288, 98304) if nv else (6144, 98304))
    shapes = list(ml4.shapes(fmt))
    assert [(t, name, p.n, p.k, p.repeat) for t, name, p in shapes] == [
        (1, "w13", 12288, 6144, 4), (1, "w2", 6144, 6144, 1),
        (16, "w13", 768, 6144, 4), (16, "w2", 6144, 384, 1)]
    for _, _, p in shapes:
        assert p.group == (16 if nv else 32) and p.pack == 2
        if not nv:
            assert p.schedule()["FMT"] == "quark_mxfp4"
            with pytest.raises(ValueError, match="NVFP4"):
                p.schedule("packed")
            continue
        assert p.schedule()["FMT"] == "modelopt_nvfp4"
        assert p.schedule("packed")["VARIANT"] == "packed"
        assert p.schedule("packed", aligned=False)["VARIANT"] == "direct"
    tail = packed.Projection("modelopt_nvfp4", 3, 45, 80, 4)
    assert tail.schedule()["VARIANT"] == "direct"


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
    monkeypatch.setattr(ml4, "plan", lambda fmt: iter([("sample", record, "unused", 1000)]))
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


def test_calibration_tensor_order():
    v = [t for e in sorted(range(128), key=str) for t in (1., e+1., 2., e+2., 1., e+1.)]
    data = ml4.calibration(struct.pack("<768f", *v))
    assert all(data[e, 2] == (2., e+2.) for e in range(128))
    assert data[127, 1] == data[127, 3] == (1., 128.)


def test_all_calibration(tmp_path, monkeypatch):
    jobs = list(ml4.calibration_plan())
    assert len(jobs) == 69
    assert sum(e["length"] for _, e, _, _ in jobs) == ml4.EXTRA_TOTAL
    monkeypatch.setattr(ml4, "read_range", lambda *a: pytest.fail("unexpected read"))
    with pytest.raises(ValueError, match="NVFP4"):
        ml4.fetch(tmp_path, ml4.EXTRA_TOTAL, extra=True)
    with pytest.raises(ValueError, match="budget"):
        ml4.fetch(tmp_path, ml4.EXTRA_TOTAL-1, fmt="nvfp4", extra=True)
    payload = struct.pack("<768f", *([1.] * 768))
    digest = hashlib.sha256(payload).hexdigest()
    primary = [job for job in ml4.plan("nvfp4") if job[0].endswith(".scalars")]
    monkeypatch.setattr(ml4, "plan", lambda fmt: iter(primary))
    monkeypatch.setattr(ml4, "calibration_plan", lambda: iter(jobs))
    for name, entry, _, _ in primary + jobs:
        entry["sha256"] = digest
        (tmp_path/(name+".bin")).write_bytes(payload)
    assert ml4.audit_calibration(tmp_path, tmp_path) == dict(layers=71, experts=9088, scalars=54528)
    (tmp_path/"2.scalars.bin").write_bytes(bytes(3072))
    with pytest.raises(ValueError, match="SHA"):
        ml4.audit_calibration(tmp_path, tmp_path)


@pytest.mark.parametrize("index,value", [(1, 3.), (0, 2.), (2, 5.), (3, 0.), (7, float("nan")), (8, -1.)])
def test_calibration_reject(index, value):
    v = [1.] * 768
    v[index] = value
    with pytest.raises(ValueError):
        ml4.calibration(struct.pack("<768f", *v))
