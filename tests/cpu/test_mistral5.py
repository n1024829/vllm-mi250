import hashlib
import json
import struct

import pytest

from vllm_cdna2.catalog import model_shape
from vllm_cdna2.models.mistral5 import mistral5 as m5


@pytest.mark.parametrize(
    "name,dim,latent,inner,count,total,cap,space",
    [
        ("nano", 3072, 768, 4096, 4, 63290582542, 297441133, "score"),
        ("flash", 5632, 1536, 7168, 13, 258266030870, 917179459, "logit"),
    ],
)
def test_model_lock_and_shapes(name, dim, latent, inner, count, total, cap, space):
    model, lock = m5.fixture(name)
    assert not model["gated"] and len(model["revision"]) == 40
    assert model["weight_bytes"] == total and len(lock["shards"]) == count
    assert model["config"]["moe"]["router_bias_space"] == space
    assert model_shape(model) == dict(
        hidden=dim,
        latent=latent,
        intermediate=inner,
        experts=512,
        topk=10,
        shared_intermediate=inner,
        loop_passes=1,
    )
    assert sum(job[3] for job in m5.files(lock, True)) == cap
    assert len({job[0] for job in m5.files(lock, True)}) == len(list(m5.files(lock, True)))
    up, down = m5.projections(model)
    assert up.weight_shape == (512, inner, latent // 2)
    assert down.scale_shape == (512, latent, inner // 32)
    assert (up.repeat, down.repeat) == (10, 1)
    for e in lock["experts"]:
        for i, p in enumerate((up, down), 1):
            for key, shape in (("weight", p.weight_shape), ("weight_scale", p.scale_shape)):
                t = lock["ranges"][f"layers.5.experts.{e}.w{i}.{key}"]
                assert t["dtype"] == "U8" and tuple(t["shape"]) == shape[1:]
    pattern = model["config"]["hybrid_layer_pattern"]
    assert len(pattern) == model["config"]["n_layers"]
    assert pattern[5:7] == "*E"
    assert model["config"]["mtp"]["depth"] == 3
    assert bool(model["config"]["mtp"].get("shortcut_moe")) == (name == "nano")
    for split in (1, 2, 4, 8):
        a, b = m5.projections(model, split)
        assert a.n * split == inner == b.k * split
        assert a.k == b.n == latent
        assert b.schedule("packed")["VARIANT"] == "packed"
        plan = m5.capacity(model, 8192, split)
        assert plan["weights"] <= total and plan["cache"] == 8192 * (660 * pattern.count("*") + 1156)
        assert sum(plan[k] for k in ("remaining", "weights", "state", "cache")) == 64 << 30
        partition = m5.capacity(model, 8192, split, additional=8192)
        assert partition["remaining"] - plan["remaining"] == 8192 - 8192 // split
    with pytest.raises(ValueError, match="additional"):
        m5.capacity(model, 8192, 2, additional=1)
    for args in ((0, 1), (2**20 + 1, 1), (1, 3), (1, 0)):
        with pytest.raises(ValueError):
            m5.capacity(model, *args)


def test_offline_and_budget_preflight(tmp_path, monkeypatch):
    _, lock = m5.fixture("nano")
    monkeypatch.setattr(m5.urllib.request, "urlopen", lambda *a, **k: pytest.fail("unexpected network"))
    with pytest.raises(FileNotFoundError, match="offline"):
        m5.stage(tmp_path, lock, True)
    with pytest.raises(ValueError, match="budget"):
        m5.stage(tmp_path, lock, True, 297441132)
    path = tmp_path / "params.json"
    path.write_bytes(b"x" * lock["assets"]["params.json"]["size"])
    with pytest.raises(ValueError, match="Changed staged"):
        m5.stage(tmp_path, lock, False, 999999999)
    assert path.read_bytes().startswith(b"x")


@pytest.mark.parametrize("name,cap,unique", [("nano", 261046993, 22), ("flash", 803009895, 21)])
def test_draft_reuses_only_proven_experts(name, cap, unique):
    model, lock = m5.fixture(name, draft=True)
    assert sum(job[3] for job in m5.files(lock, True)) == cap
    assert len(lock["cases"]) == 3
    assert all(0 <= row["token"] < 1024 for row in lock["cases"])
    ids = {e for row in lock["cases"] for e in row["experts"]}
    assert len(ids) == unique
    assert {k for k in lock["ranges"] if ".experts." in k} == {
        f"mtp_layers.0.experts.{e}.w{p}.{suffix}"
        for e in ids
        for p in (1, 2)
        for suffix in ("weight", "weight_scale")
    }
    for key in ("tok_embeddings.weight", "output.weight"):
        assert lock["ranges"][key]["shape"] == [1024, model["config"]["dim"]]
    assert ("mtp_layers.0.shortcut_moe_pre_norm.weight" in lock["ranges"]) == (name == "nano")
    assert any(j[0].startswith("draft/") for j in m5.files(lock, True))


def test_split_requests_and_invalid_data(tmp_path, monkeypatch):
    data = b"abcdefghij"
    cases = [("rows.bin", "shard", 20, len(data), hashlib.sha256(data).hexdigest(), 120)]
    monkeypatch.setattr(m5, "files", lambda *a: cases)
    monkeypatch.setattr(m5, "MAX_HEADER", 4)
    calls = []

    def fetch(url, start, end, size, budget):
        assert size == 120
        calls.append((start, end))
        budget.reserve(end - start + 1)
        return data[start - 20 : end - 19]

    lock = {"id": "local", "revision": "test"}
    monkeypatch.setattr(m5, "read_range", fetch)
    m5.stage(tmp_path, lock, True, 10)
    assert calls == [(20, 23), (24, 27), (28, 29)]
    assert (tmp_path / "rows.bin").read_bytes() == data
    m5.stage(tmp_path, lock, True, 0)
    monkeypatch.setattr(m5, "read_range", lambda *a: b"x")
    with pytest.raises(ValueError, match="Changed source"):
        m5.stage(tmp_path / "new", lock, True, 10)
    assert not (tmp_path / "new" / "rows.bin").exists()


@pytest.mark.parametrize("fault", ["index", "gap", "shape", "offset", "overrun", "header"])
def test_reject_inconsistent_header_or_range(tmp_path, fault):
    model, lock = m5.fixture("nano")
    name = "layers.0.attention_norm.weight"
    file = m5.shard(1, 1)
    entry = dict(shape=[3 if fault == "shape" else 2], dtype="BF16", data_offsets=[int(fault == "gap"), 4])
    body = json.dumps({name: entry}).encode()
    raw = struct.pack("<Q", len(body)) + body
    (tmp_path / (file + ".header")).write_bytes(raw)
    (tmp_path / "params.json").write_text(json.dumps(model["config"]))
    index = dict(metadata=dict(total_size=4), weight_map={name: "" if fault == "index" else file})
    (tmp_path / "consolidated.safetensors.index.json").write_text(json.dumps(index))
    lock["shards"] = {
        file: dict(
            size=len(raw) + 4 + int(fault == "overrun"),
            header_bytes=len(raw),
            header_sha256="" if fault == "header" else hashlib.sha256(raw).hexdigest(),
        )
    }
    lock["ranges"] = {
        name: dict(shard=1, length=4, offset=len(raw) + int(fault == "offset"), dtype="BF16", shape=[2])
    }
    with pytest.raises(ValueError, match="Header mismatch|Bad index|Sample does not|file size"):
        m5.audit(tmp_path, model, lock)
