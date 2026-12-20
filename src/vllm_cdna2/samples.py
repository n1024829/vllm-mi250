"""Bounded safetensors reads. Accept only matching HTTP 206 byte slices."""

import hashlib
import json
import re
import struct
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

from vllm_cdna2.catalog import DATA, models
from vllm_cdna2.io import save

MAX_HEADER = 4 << 20
MAX_SLICE = 1 << 20


@dataclass
class Budget:
    remaining: int

    def reserve(self, count):
        if count <= 0 or count > self.remaining:
            raise ValueError("Transfer budget exhausted")
        self.remaining -= count


def read_range(url, start, end, total, budget, opener=urllib.request.urlopen):
    count = end - start + 1
    if not 0 <= start <= end < total or not 0 < count <= MAX_HEADER:
        raise ValueError("Invalid or oversized byte range")
    budget.reserve(count)
    requested = urllib.request.Request(
        url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
    )
    with opener(requested, timeout=30) as response:
        if (
            response.status != 206
            or response.headers.get("Content-Range") != f"bytes {start}-{end}/{total}"
            or response.headers.get("Content-Encoding", "identity") != "identity"
            or response.headers.get("Content-Length") not in (None, str(count))
        ):
            raise ValueError("Server did not honour the exact byte range")
        data = response.read(count)
        if len(data) != count:
            raise ValueError("Incomplete range body")
        return data


def tensor_header(url, total, budget):
    size = struct.unpack("<Q", read_range(url, 0, 7, total, budget))[0]
    if not 0 < size <= MAX_HEADER:
        raise ValueError("Invalid safetensors header length")
    header = json.loads(read_range(url, 8, 7 + size, total, budget))
    if not isinstance(header, dict):
        raise ValueError("Expected a safetensors header mapping")
    return 8 + size, header


def sample_plan():
    return json.loads((DATA / "samples.json").read_text(encoding="utf-8"))


def fetch_samples(output, cap, *, headers_only=False):
    """Fetch prefixes only. Prefix bytes establish provenance, not a layer oracle."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    budget = Budget(cap)
    records = []
    known = models()
    for job in sample_plan()["jobs"]:
        model = known[job["model"]]
        file = job["file"]
        url = f"https://huggingface.co/{model['id']}/resolve/{model['revision']}/{quote(file)}"
        record = {
            "model": model["id"],
            "revision": model["revision"],
            "file": file,
            "format": job["format"],
            "tensors": [],
            "fixture_kind": "checkpoint_prefix",
        }
        try:
            offset, header = tensor_header(url, job["bytes"], budget)
            for name, meta in sorted(header.items()):
                if not re.search(job["select"], name):
                    continue
                left, right = meta["data_offsets"]
                if not 0 <= left < right <= job["bytes"] - offset:
                    raise ValueError("Tensor outside shard")
                count = min(right - left, min(job["per_tensor_bytes"], MAX_SLICE))
                row = {
                    "tensor": name,
                    "dtype": meta["dtype"],
                    "shape": meta["shape"],
                    "offset": offset + left,
                    "prefix_bytes": count,
                    "tensor_bytes": right - left,
                }
                if not headers_only:
                    data = read_range(url, offset + left, offset + left + count - 1, job["bytes"], budget)
                    key = hashlib.sha256(data).hexdigest()
                    (output / (key + ".bin")).write_bytes(data)
                    row["sha256"] = key
                record["tensors"].append(row)
            record["status"] = "captured" if record["tensors"] else "blocked"
        except (OSError, ValueError, KeyError, TypeError) as error:
            record["status"] = "blocked"
            record["error"] = str(error)
        records.append(record)
        save(
            output / "samples.json",
            {
                "schema_version": 1,
                "reserved_bytes": cap - budget.remaining,
                "headers_only": headers_only,
                "sources": records,
            },
        )
    return records
