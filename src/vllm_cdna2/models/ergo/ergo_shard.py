"""Assemble and authenticate exactly one pinned Amazon Ergo shard. Offline by default."""
import argparse
import hashlib
import json
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from vllm_cdna2.catalog import DATA, models
from vllm_cdna2.io import read, rows, sha
from vllm_cdna2.layouts import ERGO, ergo, unique
from vllm_cdna2.models.ergo import ergo_slice
from vllm_cdna2.samples import MAX_HEADER, Budget, read_range

REVISION = "6c3135eb42c8ef2ae46eb693e1a503f57432ff26"
FILE = "model-00003-of-00065.safetensors"
SIZE = 9_711_093_768
# LFS oid from the Hugging Face model API at REVISION, independent of local slices.
SHA256 = "9420f98fc352b18fba6f41684ad1286e483f291dc83058353be47cc76ce11f2b"
URL = f"https://huggingface.co/{ERGO}/resolve/{REVISION}/{FILE}"


def tensors():
    source, = (s for s in read(DATA / "headers.lock.json")["sources"] if s["model"] == ERGO)
    ergo(models()[ERGO]["config"], source)
    if source["revision"] != REVISION or source["file"] != FILE:
        raise ValueError("Unexpected Ergo shard revision")
    return source["tensors"]


def verify(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size != SIZE or sha(path) != SHA256:
        raise ValueError("Missing or changed Ergo shard, check file size and LFS SHA-256")
    with path.open("rb") as stream:
        length, = struct.unpack("<Q", stream.read(8))
        if not 0 < length <= MAX_HEADER:
            raise ValueError("Invalid header size")
        header = json.loads(stream.read(length), object_pairs_hook=unique)
    entries = tensors()
    if {key for key in header if key.startswith(ergo_slice.PREFIX)} != {t["tensor"] for t in entries}:
        raise ValueError("Unexpected Ergo feed-forward tensor set")
    for t in entries:
        start = t["offset"] - 8 - length
        if header[t["tensor"]] != dict(shape=t["shape"], dtype=t["dtype"],
                                      data_offsets=[start, start + t["tensor_bytes"]]):
            raise ValueError(f"Changed extent for {t['tensor']}")
    return entries


def gaps(total, cached):
    """Split only the uncached intervals. Offsets and lengths are ordinary 64-bit-safe integers."""
    start = 0
    for row in [*cached, dict(start=total, end_exclusive=total)]:
        if not start <= row["start"] <= row["end_exclusive"] <= total:
            raise ValueError("Invalid cached interval")
        while start < row["start"]:
            stop = min(start + MAX_HEADER, row["start"])
            yield start, stop
            start = stop
        start = row["end_exclusive"]


def fetch(root, cap, reuse=None):
    """Journal only completed ranges. Rehash them on restart and check the entire shard before use."""
    if type(cap) is not int or cap < 0:
        raise ValueError("Expected a nonnegative transfer budget")
    path = root / FILE
    if path.exists() or path.is_symlink():
        verify(path)
        return 0
    spec, hashes = ergo_slice.locked()
    if (spec["revision"], spec["file"], spec["file_bytes"]) != (REVISION, FILE, SIZE):
        raise ValueError("Wrong Ergo slice source")
    cached = spec["ranges"] if reuse is not None else []
    work = list(gaps(SIZE, cached))
    part = root / (FILE + ".partial")
    log = root / (FILE + ".ranges.jsonl")
    if part.is_symlink() or log.is_symlink() or part.exists() != log.exists():
        raise ValueError("Invalid partial shard or journal")
    if part.exists():
        if part.stat().st_size != SIZE or part.stat().st_nlink != 1:
            raise ValueError("Unexpected partial shard")
        known = {(r["start"], r["stop"]): r["sha256"] for r in rows(log)}
        pending = []
        with part.open("rb") as f:
            for a, b in work:
                if (a, b) in known:
                    f.seek(a)
                    if hashlib.sha256(f.read(b - a)).hexdigest() == known[a, b]:
                        continue
                pending.append((a, b))
        work = pending
    need = sum(b - a for a, b in work)
    if need > cap:
        raise ValueError(f"Need {need} network bytes")
    root.mkdir(parents=True, exist_ok=True)
    if not part.exists():
        with part.open("xb") as f:
            f.truncate(SIZE)
        log.touch(exist_ok=False)
    with part.open("r+b") as f:
        for r in cached:
            f.seek(r["start"])
            f.write(ergo_slice.local(reuse, r, hashes))

    def receive(bounds):
        a, b = bounds
        data = read_range(URL, a, b - 1, SIZE, Budget(b - a))
        with part.open("r+b") as dst:
            dst.seek(a)
            dst.write(data)
        return dict(start=a, stop=b, sha256=hashlib.sha256(data).hexdigest())

    print(f"Retrieving {need} bytes in {len(work)} ranges", flush=True)
    errors = []
    with log.open("a", encoding="utf-8", buffering=1) as journal, ThreadPoolExecutor(8) as pool:
        jobs = [pool.submit(receive, bounds) for bounds in work]
        for i, task in enumerate(jobs, 1):
            try:
                record = task.result()
            except (OSError, ValueError) as exc:
                errors.append(str(exc))
                if len(errors) >= 12:
                    for job in jobs:
                        job.cancel()
                    break
            else:
                journal.write(json.dumps(record) + "\n")
            if i % 128 == 0:
                print(f"{i}/{len(jobs)} ranges processed, {len(errors)} failed", flush=True)
    if errors:
        raise ValueError(f"Retry missing ranges after {len(errors)} errors, first was {errors[0]}")
    verify(part)
    part.rename(path)
    return need


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--fetch-cap-bytes", type=int)
    cli.add_argument("--reuse", type=Path, help="Directory of the earlier verified eight-expert slices")
    args = cli.parse_args()
    if args.fetch_cap_bytes is None:
        verify(args.directory / FILE)
    else:
        print("Transferred", fetch(args.directory, args.fetch_cap_bytes, args.reuse), "bytes")
    print("Verified", SIZE, SHA256)
