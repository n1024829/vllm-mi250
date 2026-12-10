"""Validate official projection prefixes against the independent scalar decoder."""
import math
import re
import struct
from pathlib import Path

from .io import digest, read, sha
from .models import DATA
from .reference import decode


def prefixes(directory, cap, *, include_data=False):
    directory = Path(directory)
    manifest = read(directory / "samples.json")
    if manifest["reserved_bytes"] > cap:
        raise ValueError("Staged sample manifest exceeds the configured transfer cap")
    reviewed = read(DATA / "headers.lock.json")
    if digest(manifest) != reviewed["prefix_manifest_sha256"]:
        raise ValueError("Incomplete or changed official prefix manifest. Check the cap and pinned sample hashes.")
    trusted = {(s["model"], s["revision"], s["file"]): s for s in reviewed["sources"]}
    for source in manifest["sources"]:
        key = source["model"], source["revision"], source["file"]
        if key not in trusted or source["status"] != "captured":
            raise ValueError("Unexpected sample source")
        pinned = {t["tensor"]: t for t in trusted[key]["tensors"]}
        contents = {}
        for meta in source["tensors"]:
            name = meta["tensor"]
            expected = pinned.get(name)
            if not expected or not all(meta[k] == expected[k] for k in expected):
                raise ValueError(f"Header lock mismatch for {name}")
            checksum = meta.get("sha256")
            if not checksum:
                continue
            if not re.fullmatch(r"[a-f0-9]{64}", checksum):
                raise ValueError("Invalid prefix checksum")
            path = directory / (checksum + ".bin")
            if path.is_symlink() or path.stat().st_size != meta["prefix_bytes"] or sha(path) != checksum:
                raise ValueError(f"Missing or corrupted prefix for {name}")
            contents[name] = (meta, path.read_bytes())
        for name, (meta, data) in contents.items():
            if name.endswith(("w13_weight", "w2_weight", ".up_proj", ".down_proj")) and "shared_" not in name:
                if name + "_scale" not in contents:
                    continue
                sm, scales = contents[name + "_scale"]
                fmt = source["format"]
                k_stride = meta["shape"][-1]
                scale_stride = sm["shape"][-1]
                k = k_stride if fmt == "mxfp8" else k_stride * 2
                if scale_stride != math.ceil(k / (16 if fmt == "nvfp4" else 32)):
                    raise ValueError(f"Unexpected scale tiling for {name}")
                n = min(4, len(scales) // scale_stride, len(data) // k_stride)
                if n == 0:
                    continue
                outer = 1.0
                if fmt == "nvfp4":
                    if not {name + "_amax", name + "_outer_scale_denominator"} <= contents.keys():
                        continue
                    numerator = struct.unpack_from("<f", contents[name + "_amax"][1])[0]
                    denominator = struct.unpack_from("<f", contents[name + "_outer_scale_denominator"][1])[0]
                    outer = numerator / denominator
                value = decode(data[:n * k_stride], scales[:n * scale_stride],
                               n=n, k=k, fmt=fmt, row_block=1, outer=outer)
                flat = [element for row in value for element in row]
                record = {"model": source["model"], "revision": source["revision"], "format": fmt,
                       "tensor": name, "expert": 0, "rows": n, "columns": k,
                       "file": source["file"], "offset": meta["offset"], "bytes": len(data),
                       "scale_offset": sm["offset"], "scale_bytes": len(scales),
                       "weight_sha256": meta["sha256"], "scale_sha256": sm["sha256"],
                       "min": min(flat), "max": max(flat), "outer": outer,
                       "scope": "CPU decoded prefix"}
                if include_data:
                    record.update(packed=data[:n * k_stride], scales=scales[:n * scale_stride], weights=value)
                yield record
