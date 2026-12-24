import hashlib

import pytest

from vllm_cdna2.io import read
from vllm_cdna2.models.mistral5_flash import ranges


@pytest.mark.parametrize("failure", ["resume", "corrupt", "revision", "short"])
def test_verified_partial_range(tmp_path, monkeypatch, failure):
    file = "consolidated-00003-of-00013.safetensors"
    spec = (file, 3, 8, {})
    lock = dict(id="fixture", revision="version", shards={file: dict(size=13)})
    source = b"abc01234567xy"
    calls = []

    def download(url, start, n, total):
        assert url.endswith(f"/fixture/resolve/version/{file}")
        assert total == len(source)
        calls.append((start, n))
        if len(calls) == 2:
            if failure == "short":
                return b""
            raise OSError()
        return source[start : start + n]

    monkeypatch.setattr(ranges.store, "CHUNK", 3)
    monkeypatch.setattr(ranges.store, "download", download)
    path = tmp_path / f"{file[:18]}-3-8.bin"
    with pytest.raises(ValueError if failure == "short" else OSError):
        ranges._stage(tmp_path, lock, spec)
    assert not path.exists() and not path.with_suffix(".json").exists()
    if failure == "revision":
        lock["revision"] = "other"
    if failure == "corrupt":
        path.with_suffix(".resume").write_bytes(b"xxx")
    if failure in ("corrupt", "revision"):
        with pytest.raises(ValueError):
            ranges._stage(tmp_path, lock, spec)
        assert len(calls) == 2
        return
    ranges._stage(tmp_path, lock, spec)
    ranges._stage(tmp_path, lock, spec)
    assert calls == [(3, 3), (6, 3), (6, 3), (9, 2)]
    assert path.read_bytes() == b"01234567"
    assert read(path.with_suffix(".json")) == dict(
        file=file, offset=3, length=8, sha256=hashlib.sha256(b"01234567").hexdigest()
    )
