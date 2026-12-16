"""CPU-only experiment. Compare repeated whole-file SHA-256 with ordered block checks.

The first pass checks the locked SHA-256 and derives the block hashes from
the very same bytes. This tool cannot admit a checkpoint or run a GPU job.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
import math
import os
from pathlib import Path
from statistics import median
import time

from cdna2.io import digest, save, sha
from cdna2.models import MINI, models

BLOCK = 8 * 1024**2
JOB = "weight-recheck"
INDEX_SHA = "8601af2de8ee450eec8c6836f0e5ae3bc751c2915204c8d71bcea66cf344b486"
PILOT = ("whole", "blocks-8")


def identity(path):
    if not path.is_file() or path.is_symlink():
        raise ValueError("Expected a regular checkpoint shard")
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


@dataclass(frozen=True)
class Index:
    size: int
    block: int
    checksum: str
    hashes: tuple


def index(path, size, checksum, block=BLOCK):
    before = identity(path)
    if before[2] != size or size <= 0 or block <= 0:
        raise ValueError("Wrong length or block size")
    whole, hashes = sha256(), []
    with path.open("rb") as f:
        while data := f.read(block):
            whole.update(data)
            hashes.append(sha256(data).hexdigest())
    if before != identity(path) or whole.hexdigest() != checksum:
        raise ValueError("Changed shard or wrong SHA-256")
    return Index(size, block, checksum, tuple(hashes))


def recheck(path, reference, workers):
    before = identity(path)
    size, block = reference.size, reference.block
    if block <= 0 or size <= 0:
        raise ValueError("Invalid reference")
    count = (size + block - 1) // block
    if (before[2] != size or len(reference.hashes) != count or type(workers) is not int
            or not 1 <= workers <= 16):
        raise ValueError("Invalid recheck geometry")

    def part(worker):
        first, stop = count * worker // workers, count * (worker + 1) // workers
        with path.open("rb") as f:
            f.seek(first * block)
            for i in range(first, stop):
                data = f.read(block)
                if len(data) != min(block, size - i * block) or sha256(data).hexdigest() != reference.hashes[i]:
                    raise ValueError(f"Changed block {i}")
        return stop - first

    with ThreadPoolExecutor(max_workers=workers) as pool:
        checked = sum(pool.map(part, range(workers)))
    if checked != count or identity(path) != before:
        raise ValueError("Incomplete scan or changed shard")


def locked_shard():
    shard, = [entry for entry in models()[MINI]["files"] if entry["name"].startswith("model-")
              and entry["name"].endswith(".safetensors")]
    return shard


def benchmark(checkpoint, output, *, pilot=False):
    shard = locked_shard()
    path = checkpoint / shard["name"]
    before = identity(path)
    output.mkdir()
    start = time.perf_counter()
    reference = index(path, shard["size"], shard["sha256"])
    report = dict(hardware_evidence=False, execution_authorized=False, cpu_count=os.cpu_count(),
                  index_seconds=time.perf_counter()-start, index_sha256=digest(vars(reference)),
                  size=reference.size, checksum=reference.checksum, block=BLOCK, blocks=len(reference.hashes),
                  samples=[])
    arms = PILOT if pilot else ("whole", "blocks-2", "blocks-4", "blocks-8")
    if pilot and report["index_sha256"] != INDEX_SHA:
        raise ValueError("Unrecognised ordered index")
    for arm in (*arms, *reversed(arms)):
        start = time.perf_counter()
        if arm == "whole":
            if sha(path) != reference.checksum:
                raise ValueError("Wrong locked SHA-256")
        else:
            recheck(path, reference, int(arm.split("-")[1]))
        elapsed = time.perf_counter() - start
        if before != identity(path):
            raise ValueError("Checkpoint changed during benchmark")
        report["samples"].append(dict(arm=arm, seconds=elapsed))
        print(arm, elapsed, flush=True)
    report["median_s"] = {arm: median(r["seconds"] for r in report["samples"] if r["arm"] == arm)
                          for arm in arms}
    save(output / "summary.json", report)


def pilot_summary(report):
    """Validate the host-only ABBA trial and keep all four measurements in order."""
    shard = locked_shard()
    samples = report["samples"]
    if (report["checksum"] != shard["sha256"] or report["size"] != shard["size"]
            or report["index_sha256"] != INDEX_SHA or report["block"] != BLOCK
            or report["blocks"] != (shard["size"] + BLOCK - 1) // BLOCK
            or [s["arm"] for s in samples] != [*PILOT, *reversed(PILOT)]):
        raise ValueError("Wrong shard, index or verification order")
    seconds = [s["seconds"] for s in samples]
    if any(type(t) not in (int, float) or not math.isfinite(t) or t <= 0
           for t in [report["index_seconds"], *seconds]):
        raise ValueError("Invalid host timings")
    medians = {arm: median(s["seconds"] for s in samples if s["arm"] == arm) for arm in PILOT}
    if report["median_s"] != medians:
        raise ValueError("Changed host medians")
    return dict(diagnostic=True, index_sha256=INDEX_SHA, index_seconds=report["index_seconds"],
                whole_s=medians["whole"], parallel_s=medians["blocks-8"], abba_s=seconds,
                summary_sha256=digest(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    benchmark(**vars(parser.parse_args()))
