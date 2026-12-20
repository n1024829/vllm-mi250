"""Offline checks for the two-replica Small diagnostic."""

import json
import struct

import pytest

from vllm_cdna2.io import sha
from vllm_cdna2.layouts import check_shard
from vllm_cdna2.models.inkling2_small import small_cache as cache
from vllm_cdna2.models.inkling2_small import small_weights as weights


def test_pins_and_shard_gate(tmp_path):
    files = weights.lock()["files"]
    assert sum(files[k]["size"] for k in weights.SHARDS) == 390056654720
    assert all(len(files[k]["header_sha256"]) == len(files[k]["sha256"]) == 64 for k in weights.SHARDS)
    assert "mtp.safetensors" not in files
    assert weights.lock("tiny")["files"]["model.safetensors"]["size"] == 162239128
    assert weights.placement("model.llm.layers.1.mlp.experts.w13_weight") == "sharded"
    assert weights.placement("model.llm.layers.1.mlp.gate.weight") == "replicated"
    with pytest.raises(ValueError):
        weights.placement("model.llm.changed")
    path = tmp_path / "x.hdr"
    header = {"x": dict(dtype="BF16", shape=[2], data_offsets=[0, 4])}
    data = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(data)) + data)
    meta = dict(size=path.stat().st_size, sha256=sha(path))
    weights.verify_file(path, meta)
    assert check_shard(path, {"x"}, header_only_size=meta["size"] + 4) == header
    with pytest.raises(ValueError):
        check_shard(path, {"x"})
    with pytest.raises(ValueError):
        check_shard(path, {"x"}, header_only_size=meta["size"] + 3)
    path.write_bytes(b"x" * meta["size"])
    with pytest.raises(ValueError, match="Digest"):
        weights.verify_file(path, meta)
    with pytest.raises(ValueError):
        weights.verify(tmp_path)


@pytest.mark.parametrize(
    "chunk,asynchronous,required",
    [(256, False, 1482), (256, True, 1871), (512, False, 1871), (512, True, 2649)],
)
def test_cache_reuse_and_admission(chunk, asynchronous, required):
    args = (4, chunk, asynchronous)
    row = cache.replay(*args, prompt=1777, output=11)
    assert row["finished"] == [1788] * 4 and row["recycled"] and row["mixed_steps"]
    assert row["required"] == 4 * required >= row["peak_blocks"]
    assert not cache.replay(*args, usable=4 * required - 1)["admitted"]
