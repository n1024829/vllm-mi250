import json
import runpy
from pathlib import Path

import pytest

from vllm_cdna2.catalog import git_blob_id
from vllm_cdna2.io import sha

STAGE = runpy.run_path(str(Path(__file__).parents[2] / "scripts/nano-prestage.py"))


def test_host_inventory_defers_only_large_weights(tmp_path):
    weight = tmp_path / "model.safetensors"
    weight.write_bytes(b"weights")
    config = tmp_path / "config.json"
    config.write_bytes(b"config")
    expected = {
        weight.name: dict(size=7, sha256=sha(weight)),
        config.name: dict(size=6, sha256=None, git_blob=git_blob_id(config.read_bytes())),
    }
    inventory = STAGE["inventory"]
    assert inventory(tmp_path, expected, True)[weight.name]["sha256"] == sha(weight)
    weight.write_bytes(b"changed")
    assert inventory(tmp_path, expected, False)[weight.name] == {"bytes": 7}
    with pytest.raises(ValueError, match="Digest mismatch"):
        inventory(tmp_path, expected, True)
    config.write_bytes(b"broken")
    with pytest.raises(ValueError, match="Git blob mismatch"):
        inventory(tmp_path, expected, False)
    weight.write_bytes(b"partial!")
    with pytest.raises(ValueError, match="Size mismatch"):
        inventory(tmp_path, expected, False)


def test_host_inspection_requires_repository_digest_and_platform(monkeypatch):
    image = "docker.io/vllm/vllm@sha256:" + "a" * 64
    record = dict(
        Id="local", Os="linux", Architecture="amd64", RepoDigests=[image.removeprefix("docker.io/")]
    )

    def inspect(cmd, timeout):
        assert cmd[:3] == ["docker", "image", "inspect"] and cmd[-1] == image and timeout == 30
        return json.dumps(record)

    monkeypatch.setattr(STAGE["subprocess"], "check_output", inspect)
    assert STAGE["inspect_image"](image) == "local"
    record["Architecture"] = "arm64"
    with pytest.raises(ValueError):
        STAGE["inspect_image"](image)
    record.update(Architecture="amd64", RepoDigests=[])
    with pytest.raises(ValueError):
        STAGE["inspect_image"](image)
