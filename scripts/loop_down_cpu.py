"""Read Mini's loop weights, build deterministic paired inputs and audit reduction order."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from cdna2.io import save
from cdna2.models import MINI, checkpoint_check, checkpoint_identity, models
from scripts.fusion_reference import bf, unpack
from scripts.loop_down import K, LAYERS, N, ORDER, WEIGHTS_SHA256


def weights(checkpoint, *, admitted=False):
    """The protected queue already hashes the snapshot. Always pin every consumed byte."""
    before = checkpoint_identity(checkpoint)
    if errors := checkpoint_check(checkpoint, hash_weights=not admitted):
        raise ValueError(errors)
    shard, = [x for x in models()[MINI]["files"] if x["name"].startswith("model-")
              and x["name"].endswith(".safetensors")]
    result = np.empty((len(LAYERS), len(ORDER), N, K), dtype="<u2")
    with (checkpoint / shard["name"]).open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(size))
        for i, layer in enumerate(LAYERS):
            for j, stream in enumerate(ORDER):
                key = f"model.llm.layers.{layer}.controllers.{stream}.down_weight"
                meta = header[key]
                start, stop = meta["data_offsets"]
                if (meta["dtype"] != "BF16" or meta["shape"] != [N, K]
                        or stop - start != result[i, j].nbytes):
                    raise ValueError(f"Unexpected Mini tensor {key}")
                f.seek(8 + size + start)
                if f.readinto(result[i, j]) != stop - start:
                    raise ValueError(f"Short read for {key}")
    if (before != checkpoint_identity(checkpoint) or hashlib.sha256(result).hexdigest() != WEIGHTS_SHA256
            or not np.isfinite(unpack(result)).all()):
        raise ValueError("Changed checkpoint, controller digest or non-finite weights")
    return result


def inputs(layer):
    """Synthetic dest/message pairs. Round each normalised half to BF16 before projection."""
    rng = np.random.default_rng(121600 + layer)
    x = rng.standard_normal((4, 16, 2, K // 2), dtype=np.float32)
    x *= 1 / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + np.float32(1e-6))
    return bf(x.reshape(4, 16, K))


def oracle(x, w, split=1):
    """Serial FP32 accumulation. split>1 is a deliberate negative control."""
    if (x.ndim != 3 or w.ndim != 3 or w.shape[0] != x.shape[0] or w.shape[-1] != x.shape[-1]
            or x.dtype != np.uint16 or w.dtype != np.uint16 or split <= 0 or x.shape[-1] % split):
        raise ValueError("Expected compatible BF16 tensors and equal reduction lengths")
    result = []
    for a, bank in zip(x, w, strict=True):
        products = unpack(a)[:, None, :] * unpack(bank)[None, :, :]
        groups = products.reshape(*products.shape[:-1], split, -1)
        np.add.accumulate(groups, axis=-1, out=groups)
        partials = groups[..., -1]
        result.append(np.add.accumulate(partials, axis=-1)[..., -1])
    return np.asarray(result)


def study(checkpoint, dest):
    dest.mkdir(parents=True)
    banks = weights(checkpoint)
    counts = {}
    for i, layer in enumerate(LAYERS):
        x = inputs(layer)
        expected = oracle(x, banks[i])
        for chunks in (2, 4, 8):
            partial = oracle(x, banks[i], chunks)
            row = counts.setdefault(chunks, dict(words=0, fp32=0, bf16=0, first_rows=0))
            diff = bf(partial) != bf(expected)
            row["words"] += diff.size
            row["fp32"] += int((partial.view("u4") != expected.view("u4")).sum())
            row["bf16"] += int(diff.sum())
            row["first_rows"] += int(diff[:, 0].sum())
    report = dict(device_execution=False, split=counts, weights_sha256=hashlib.sha256(banks).hexdigest())
    save(dest / "summary.json", report)
    print(report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("dest", type=Path)
    study(**vars(cli.parse_args()))
