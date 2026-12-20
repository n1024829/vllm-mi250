"""Controller-only draft staging and cache tests. No access to models or network."""

from io import BytesIO

import pytest

from vllm_cdna2.io import sha
from vllm_cdna2.models.inkling2 import cpu_drafts as files
from vllm_cdna2.models.inkling2_small import small_dspark_cache as cache


def test_pins_and_scope(tmp_path):
    for name, weight, length in (
        ("small", "mtp.safetensors", 3423429800),
        ("ergo", "model.safetensors", 6476228114),
    ):
        pin = files.spec(name)
        assert set(pin["files"]) == {"config.json", weight}
        assert pin["files"][weight]["size"] == length
        assert len(pin["files"][weight]["sha256"]) == 64
        with pytest.raises(ValueError):
            files.verify(name, tmp_path)
    with pytest.raises(ValueError):
        files.spec("mini")


def test_resume_requires_exact_range(tmp_path, monkeypatch):
    path = tmp_path / "weight.part"
    path.write_bytes(b"abc")
    ranges = []

    def get(req, timeout):
        ranges.append(req.get_header("Range"))
        result = BytesIO(b"def")
        result.status = 206
        result.headers = {"Content-Range": "bytes 3-5/6", "Content-Length": "3"}
        if len(ranges) == 1:
            result.headers["Content-Range"] = "bytes 2-4/6"
        return result

    monkeypatch.setattr(files.urllib.request, "urlopen", get)
    with pytest.raises(ValueError):
        files.retrieve("https://example.invalid/test", path, 6)
    assert path.read_bytes() == b"abc"
    files.retrieve("https://example.invalid/test", path, 6)
    assert ranges == ["bytes=3-"] * 2 and path.read_bytes() == b"abcdef"
    lock = dict(size=6, sha256=sha(path))
    path.write_bytes(b"abcdeF")
    with pytest.raises(ValueError):
        files.check(path, lock)


@pytest.mark.parametrize(
    "chunk,asynchronous,blocks",
    [(256, False, 1499), (256, True, 1888), (512, False, 1888), (512, True, 2666)],
)
def test_rollback(chunk, asynchronous, blocks):
    for n in (2, 3, 4):
        result = cache.simulate(n, chunk, asynchronous, prompt=1793, output=265)
        assert result["finished"] == [2058] * n
        assert result["peak_blocks"] <= result["required"] == n * blocks
        assert result["reused_blocks"] and all(result["accepted_histogram"])
        assert result["rewritten_group_rows"] == 17 * result["rejected_tokens"] > 0
        assert not cache.simulate(n, chunk, asynchronous, available=n * blocks - 1)["admitted"]


def test_draft_weight_placement_and_tail():
    assert cache.draft_bytes() == 546202128
    assert cache.simulate(2, 256, False, prompt=1, output=1)["rejected_tokens"] == 0
    with pytest.raises(ValueError):
        cache.simulate(8, 512, True)
