"""Pinned Layer 1 weights for the sparse, single-input Ergo CPU experiment."""

import argparse
import hashlib
from pathlib import Path

from vllm_cdna2.catalog import DATA, models
from vllm_cdna2.io import digest, read
from vllm_cdna2.layouts import ERGO, ergo
from vllm_cdna2.samples import MAX_HEADER, Budget, read_range, sample_plan

LOCK = DATA / "ergo-slice.lock.json"
PREFIX = "layers.1.feed_forward."
EXPERT_KEYS = {"up_proj", "up_proj_scale", "down_proj", "down_proj_scale", "expert_output_norm.scale"}
TOTAL = 558_138_368


def plan():
    """Absolute, end-exclusive byte ranges. Only the five expert-indexed tensors are sliced."""
    (source,) = (s for s in read(DATA / "headers.lock.json")["sources"] if s["model"] == ERGO)
    ergo(models()[ERGO]["config"], source)
    (job,) = (j for j in sample_plan()["jobs"] if j["model"] == ERGO and j["file"] == source["file"])
    probe = read(DATA / "probes.lock.json")[ERGO + "/" + PREFIX + "up_proj"]["support"]
    ids = sorted(probe["sparse_input_topk"])
    if len(ids) != 8 or len(set(ids)) != 8 or not 0 <= ids[0] <= ids[-1] < 256:
        raise ValueError("Expected eight distinct Ergo experts")
    ranges = []
    for tensor in source["tensors"]:
        name = tensor["tensor"].removeprefix(PREFIX)
        bank = name in EXPERT_KEYS
        size = tensor["tensor_bytes"] // (256 if bank else 1)
        for expert in ids if bank else [None]:
            start = tensor["offset"] + (expert or 0) * size
            ranges.append(
                dict(
                    tensor=tensor["tensor"], expert=expert, start=start, end_exclusive=start + size, size=size
                )
            )
    ranges.sort(key=lambda r: r["start"])
    end = 0
    for row in ranges:
        if not end <= row["start"] < row["end_exclusive"] <= job["bytes"]:
            raise ValueError("Overlapping or out-of-shard Ergo range")
        end = row["end_exclusive"]
    if len(ranges) != 45 or sum(r["size"] for r in ranges) != TOTAL:
        raise ValueError("Unexpected Ergo sample budget")
    return dict(
        model=ERGO,
        revision=source["revision"],
        file=source["file"],
        file_bytes=job["bytes"],
        experts=ids,
        ranges=ranges,
    )


def filename(row):
    name = row["tensor"].removeprefix(PREFIX)
    return name + ("" if row["expert"] is None else f".{row['expert']:03d}") + ".bin"


def download(spec, row, budget):
    url = f"https://huggingface.co/{ERGO}/resolve/{spec['revision']}/{spec['file']}"
    data = bytearray()
    for start in range(row["start"], row["end_exclusive"], MAX_HEADER):
        stop = min(start + MAX_HEADER, row["end_exclusive"])
        data.extend(read_range(url, start, stop - 1, spec["file_bytes"], budget))
    return data


def locked():
    spec, lock = plan(), read(LOCK)
    if lock["plan_sha256"] != digest(spec) or set(lock["sha256"]) != {filename(r) for r in spec["ranges"]}:
        raise ValueError("Changed Ergo slice plan")
    return spec, lock["sha256"]


def verify(row, data, hashes):
    name = filename(row)
    if len(data) != row["size"] or hashlib.sha256(data).hexdigest() != hashes[name]:
        raise ValueError(f"Invalid Ergo slice size or SHA-256 for {name}")


def local(root, row, hashes):
    path = root / filename(row)
    if path.is_symlink() or not path.is_file() or path.stat().st_size != row["size"]:
        raise ValueError(f"Missing or invalid Ergo slice {path}")
    data = bytearray(path.read_bytes())
    verify(row, data, hashes)
    return data


def arrays(root):
    """Use the same compact, ascending expert order for CPU and Triton interpreter checks."""
    import numpy as np

    spec, hashes = locked()
    (header,) = (s for s in read(DATA / "headers.lock.json")["sources"] if s["model"] == ERGO)
    shapes = {t["tensor"]: t for t in header["tensors"]}
    dtypes = {"U8": np.uint8, "BF16": np.uint16, "F32": np.float32}
    weights = {}
    for row in spec["ranges"]:
        name = row["tensor"].removeprefix(PREFIX)
        meta = shapes[row["tensor"]]
        data = np.frombuffer(local(root, row, hashes), dtype=dtypes[meta["dtype"]])
        if row["expert"] is None:
            weights[name] = data.reshape(meta["shape"])
        else:
            if name not in weights:
                weights[name] = np.empty((len(spec["experts"]), *meta["shape"][1:]), dtype=data.dtype)
            weights[name][spec["experts"].index(row["expert"])] = data.reshape(meta["shape"][1:])
    return weights, spec["experts"]


def prepare(root, cap=None):
    spec, hashes = locked()
    missing = [r for r in spec["ranges"] if not (root / filename(r)).exists()]
    need = sum(r["size"] for r in missing)
    if cap is not None and (type(cap) is not int or cap < need):
        raise ValueError(f"Need {need} bytes for missing Ergo slices")
    budget = Budget(need)
    for row in spec["ranges"]:
        if row not in missing or cap is None:
            local(root, row, hashes)
            continue
        root.mkdir(parents=True, exist_ok=True)
        data = download(spec, row, budget)
        verify(row, data, hashes)
        with (root / filename(row)).open("xb") as f:
            f.write(data)
    return need


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--fetch-cap-bytes", type=int, help="Explicitly enable bounded HTTPS reads")
    args = parser.parse_args()
    count = prepare(args.directory, args.fetch_cap_bytes)
    print(f"Verified {TOTAL} bytes across 45 ranges. Downloaded {count} bytes.")
