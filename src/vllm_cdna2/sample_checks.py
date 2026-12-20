"""Validate official projection prefixes against the independent scalar decoder."""

import hashlib
import math
import re
import struct
from pathlib import Path

from vllm_cdna2.catalog import DATA, model_shape, models
from vllm_cdna2.io import digest, read, sha
from vllm_cdna2.kernels.common.reference.numerics import route
from vllm_cdna2.kernels.common.reference.reference import decode


def _values(meta, data):
    if meta["dtype"] == "BF16":
        values = [struct.unpack("<f", b"\0\0" + v)[0] for (v,) in struct.iter_unpack("2s", data)]
    elif meta["dtype"] == "F32":
        values = [v for (v,) in struct.iter_unpack("<f", data)]
    else:
        raise ValueError("Expected BF16 or F32 support tensor")
    if not values or not all(map(math.isfinite, values)):
        raise ValueError("Empty or non-finite support tensor")
    return values


def _fingerprint(values):
    if not values or not all(map(math.isfinite, values)):
        raise ValueError("Missing or invalid scalar results")
    return hashlib.sha256(struct.pack(f"<{len(values)}d", *values)).hexdigest()


def _dots(rows):
    return [math.fsum(x * ((i % 7) - 3) / 16 for i, x in enumerate(row)) for row in rows]


def _support(source, contents):
    """Use all complete rows and distinguish partial routers from full-width decisions."""
    item = models()[source["model"]]
    shape = model_shape(item)
    hidden, width, top = (shape[k] for k in ("hidden", "experts", "topk"))
    ergo = bool(shape["shared_intermediate"])
    config = item["config"].get("text_config", item["config"])
    factor = config["moe_routed_scaling_factor" if ergo else "route_scale"]

    def tensor(suffix, dims):
        ((meta, data),) = [v for name, v in contents.items() if name.endswith(suffix)]
        if meta["shape"] != dims:
            raise ValueError(f"Unexpected support tensor shape for {suffix}")
        return _values(meta, data)

    bias = tensor("router_bias" if ergo else "gate.bias", [width])
    if len(bias) != width:
        raise ValueError("Missing router bias entries")
    ids, _ = route([0.0] * width, bias, top, factor, ergo=ergo)
    stride = width if ergo else hidden
    gate = tensor("gate_kernel" if ergo else "gate.weight", [hidden, width] if ergo else [width, hidden])
    count = len(gate) // stride
    if count == 0:
        raise ValueError("No complete router rows")
    rows = [gate[i * stride : (i + 1) * stride] for i in range(count)]
    # Ergo has [input, expert] storage. Set unsampled input coordinates to zero.
    logits = _dots(zip(*rows) if ergo else rows)
    checks = {
        "bias_entries": width,
        "zero_input_topk": ids,
        "router_rows": count,
        "router_columns": stride,
        "router_dot_sha256": _fingerprint(logits),
        "router_tail_values": len(gate) % stride,
    }
    if not ergo:
        # Seven complete expert rows do not establish the global top eight.
        return checks
    checks["sparse_input_topk"] = route(logits, bias, top, factor, ergo=True)[0]
    shared = shape["shared_intermediate"]
    for name, dims in (("shared_up_proj", [shared, hidden]), ("shared_down_proj", [hidden, shared])):
        data = tensor(name, dims)
        if len(data) % dims[1]:
            raise ValueError("Incomplete shared row")
        dots = _dots(data[i : i + dims[1]] for i in range(0, len(data), dims[1]))
        checks[name] = {"rows": len(dots), "dot_sha256": _fingerprint(dots)}
    for suffix, dims in (
        (".expert_output_norm.scale", [width, hidden]),
        (".shared_expert_output_norm.scale", [hidden]),
    ):
        scale = tensor(suffix, dims)
        if len(scale) % hidden:
            raise ValueError("Incomplete RMS scale")
        probe = [(i % 17 - 8) / 8 for i in range(hidden)]
        rms = math.sqrt(math.fsum(x * x for x in probe) / hidden + config["rms_norm_eps"])
        normed = [probe[i % hidden] / rms * v for i, v in enumerate(scale)]
        checks[suffix[1:]] = {"rows": len(scale) // hidden, "rms_sha256": _fingerprint(normed)}
    return checks


def prefixes(directory, cap, *, include_data=False):
    expected = read(DATA / "probes.lock.json")
    seen = set()
    for row in _observations(directory, cap, include_data=include_data):
        key = row["model"] + "/" + row["tensor"]
        check = {"rows": row["rows"], "dot_sha256": row["dot_sha256"], "support": row["support"]}
        if key in seen or check != expected.get(key):
            raise ValueError(f"Official scalar probe mismatch for {key}")
        seen.add(key)
        yield row
    if seen != set(expected):
        raise ValueError("Incomplete official scalar probe set")


def _observations(directory, cap, *, include_data=False):
    directory = Path(directory)
    manifest = read(directory / "samples.json")
    if manifest["reserved_bytes"] > cap:
        raise ValueError("Staged sample manifest exceeds the configured transfer cap")
    reviewed = read(DATA / "headers.lock.json")
    if digest(manifest) != reviewed["prefix_manifest_sha256"]:
        raise ValueError(
            "Incomplete or changed official prefix manifest. Check the cap and pinned sample hashes."
        )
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
        support = _support(source, contents)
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
                n = min(meta["shape"][-2], len(scales) // scale_stride, len(data) // k_stride)
                if n == 0:
                    continue
                outer = 1.0
                if fmt == "nvfp4":
                    if not {name + "_amax", name + "_outer_scale_denominator"} <= contents.keys():
                        continue
                    numerator = struct.unpack_from("<f", contents[name + "_amax"][1])[0]
                    denominator = struct.unpack_from("<f", contents[name + "_outer_scale_denominator"][1])[0]
                    if not math.isfinite(denominator) or denominator <= 0:
                        raise ValueError("Invalid NVFP4 outer denominator")
                    outer = numerator / denominator
                value = decode(
                    data[: n * k_stride],
                    scales[: n * scale_stride],
                    n=n,
                    k=k,
                    fmt=fmt,
                    row_block=1,
                    outer=outer,
                )
                flat = [element for row in value for element in row]
                record = {
                    "model": source["model"],
                    "revision": source["revision"],
                    "format": fmt,
                    "tensor": name,
                    "expert": 0,
                    "rows": n,
                    "columns": k,
                    "file": source["file"],
                    "offset": meta["offset"],
                    "bytes": len(data),
                    "scale_offset": sm["offset"],
                    "scale_bytes": len(scales),
                    "weight_sha256": meta["sha256"],
                    "scale_sha256": sm["sha256"],
                    "min": min(flat),
                    "max": max(flat),
                    "outer": outer,
                    "scope": "CPU decoded prefix",
                    "support": support,
                    "dot_sha256": _fingerprint(_dots(value)),
                }
                if include_data:
                    record.update(
                        packed=data[: n * k_stride], scales=scales[: n * scale_stride], weights=value
                    )
                yield record
