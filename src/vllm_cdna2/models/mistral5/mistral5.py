"""Pinned Mistral 5 desktop fixtures. Offline unless an explicit fetch budget is given."""

import argparse
import hashlib
import json
import math
import struct
import urllib.request
from pathlib import Path

from vllm_cdna2.catalog import DATA, MISTRAL5, model_shape, models
from vllm_cdna2.io import read, save, sha
from vllm_cdna2.kernels.common.nvfp4.packed import Projection, align
from vllm_cdna2.samples import MAX_HEADER, Budget, read_range

SIZES = {"BF16": 2, "F32": 4, "U8": 1}
FORK = "16916ca8d880553d3fa46e40715654c1b6d2f2c3"


def projections(model, split=1):
    """Intermediate-axis TP slices. All experts are local, latent width is replicated."""
    s = model_shape(model)
    if type(split) is not int or split < 1 or s["intermediate"] % (32 * split):
        raise ValueError("TP slice cuts an MX group")
    n, k = s["intermediate"] // split, s["latent"]
    return (Projection("mxfp4", s["experts"], n, k, s["topk"]), Projection("mxfp4", s["experts"], k, n, 1))


def schedule(n, k, mode, rows, *, experts=1, repeat=1):
    """Return specialized decode, single-tile or paired prefill launch constants."""
    if (
        mode not in ("packed", "trunc_signed", "lookup", "bf16")
        or any(type(i) is not int or i <= 0 for i in (n, k, rows, experts, repeat))
        or k % 64
        or n % 4
        or (mode == "packed" and n % 32)
        or (mode != "packed" and (experts != 1 or repeat != 1))
    ):
        raise ValueError("Unsupported Mistral projection")
    params = dict(E=experts, K=k, N=n, REPEAT=repeat, MODE=mode)
    if rows <= 4:
        return dict(**params, BN=8 if n % 8 == 0 else 4, BK=128 if k % 128 == 0 else 64)
    # Grouped routes use a common width across W1/W2. Prefer pairs for
    # long contiguous runs, single tiles when experts are lightly loaded.
    paired = rows >= (256 if mode == "packed" else 32)
    return dict(**params, BM=32 if paired else 16, BN=32, BK=64)


def route_tiles(ids, experts, bm):
    """Reuse Mini's compact layout, pairing only adjacent tiles of one expert."""
    if bm not in (16, 32):
        raise ValueError("Unsupported tile width")
    slots, owners, end = align(ids, 0, experts)
    if bm == 16:
        return slots, owners, end
    paired, tiles = [], []
    i = 0
    while i < len(owners):
        e = owners[i]
        count = 2 if i + 1 < len(owners) and owners[i + 1] == e else 1
        paired.extend(slots[16 * i : 16 * (i + count)])
        if count == 1:
            paired.extend([len(ids)] * 16)
        tiles.append(e)
        i += count
    return paired, tiles, [len(paired)]


def shard(number, count):
    return f"consolidated-{number:05}-of-{count:05}.safetensors"


def fixture(name, *, draft=False):
    model = models()[MISTRAL5[name]]
    lock = read(DATA / f"mistral5-{name}.lock.json")
    shards = lock["shards"]
    if (
        any(lock[k] != model[k] for k in ("id", "revision"))
        or sum(f["size"] for f in shards.values()) != model["weight_bytes"]
        or set(shards) != {shard(i + 1, len(shards)) for i in range(len(shards))}
        or set(lock["assets"]) != {"params.json", "consolidated.safetensors.index.json"}
    ):
        raise ValueError("Mistral 5 snapshot mismatch")
    moe = model["config"]["moe"]
    routes = [lock["experts"]]
    if draft:
        extra = read(DATA / f"mistral5-{name}-draft.lock.json")
        if (
            any(extra[k] != model[k] for k in ("id", "revision"))
            or len(extra["cases"]) != model["config"]["mtp"]["depth"]
        ):
            raise ValueError("Draft fixture mismatch")
        lock.update(cases=extra["cases"], ranges=extra["ranges"])
        routes = [row["experts"] for row in lock["cases"]]
    for ids in routes:
        if (
            len(set(ids)) != len(ids)
            or len(ids) != moe["num_experts_per_tok"]
            or any(type(e) is not int or not 0 <= e < moe["num_experts"] for e in ids)
        ):
            raise ValueError("Invalid expert selection")
    for key, t in lock["ranges"].items():
        f = shards[shard(t["shard"], len(shards))]
        if (
            not key.isascii()
            or not key.replace(".", "").isidentifier()
            or t["length"] != byte_count(t)
            or not f["header_bytes"] <= t["offset"] <= f["size"] - t["length"]
        ):
            raise ValueError(f"Invalid sample range for {key}")
    return model, lock


def byte_count(t):
    if t["dtype"] not in SIZES or any(type(d) is not int or d <= 0 for d in t["shape"]):
        raise ValueError("Invalid tensor geometry")
    return math.prod(t["shape"]) * SIZES[t["dtype"]]


def files(lock, samples):
    """Yield local names, pinned URL suffixes, offsets, lengths, hashes and remote sizes."""
    for key, f in lock["assets"].items():
        yield key, key, 0, f["size"], f["sha256"], None
    for key, f in lock["shards"].items():
        yield key + ".header", key, 0, f["header_bytes"], f["header_sha256"], f["size"]
    if samples:
        folder = "draft/" if "cases" in lock else "sample/"
        for key, t in lock["ranges"].items():
            file = shard(t["shard"], len(lock["shards"]))
            yield (
                folder + key + ".bin",
                file,
                t["offset"],
                t["length"],
                t["sha256"],
                lock["shards"][file]["size"],
            )


def stage(root, lock, samples, cap=None):
    jobs = list(files(lock, samples))
    missing = []
    for job in jobs:
        local, _, _, size, checksum, _ = job
        path = root / local
        if not path.exists():
            missing.append(job)
        elif path.stat().st_size != size or sha(path) != checksum:
            raise ValueError(f"Changed staged file {path}")
    if not missing:
        return
    required = sum(job[3] for job in missing)
    if cap is None:
        raise FileNotFoundError(f"Missing {root / missing[0][0]} (offline, need {required} bytes)")
    if type(cap) is not int or cap < required:
        raise ValueError(f"Need a fetch budget of {required} bytes")
    budget = Budget(required)
    for local, key, start, size, checksum, total in missing:
        url = f"https://huggingface.co/{lock['id']}/resolve/{lock['revision']}/{key}"
        if total is None:
            budget.reserve(size)
            with urllib.request.urlopen(url, timeout=30) as response:
                data = response.read(size)
        else:
            data = bytearray()
            for offset in range(start, start + size, MAX_HEADER):
                end = min(offset + MAX_HEADER, start + size)
                data.extend(read_range(url, offset, end - 1, total, budget))
        if len(data) != size or hashlib.sha256(data).hexdigest() != checksum:
            raise ValueError(f"Changed source for {local}")
        path = root / local
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as handle:
            handle.write(data)


def audit(root, model, lock):
    """Reconcile the entire index, contiguous shard extents and every sampled row."""
    config = read(root / "params.json")
    if config != model["config"]:
        raise ValueError("Model configuration changed")
    index = read(root / "consolidated.safetensors.index.json")
    headers = {}
    total = 0
    for file, meta in lock["shards"].items():
        raw = (root / (file + ".header")).read_bytes()
        if (
            len(raw) != meta["header_bytes"]
            or struct.unpack("<Q", raw[:8])[0] != len(raw) - 8
            or hashlib.sha256(raw).hexdigest() != meta["header_sha256"]
        ):
            raise ValueError(f"Header mismatch in {file}")
        tensors = json.loads(raw[8:])
        tensors.pop("__metadata__", None)
        cursor = 0
        for key, t in sorted(tensors.items(), key=lambda pair: pair[1]["data_offsets"][0]):
            begin, end = t["data_offsets"]
            if (
                key in headers
                or index["weight_map"].get(key) != file
                or begin != cursor
                or end - begin != byte_count(t)
            ):
                raise ValueError(f"Bad index, shape or offsets for {key}")
            if key in lock["ranges"]:
                r = lock["ranges"][key]
                if (
                    shard(r["shard"], len(lock["shards"])) != file
                    or r["offset"] != begin + len(raw)
                    or r["length"] > end - begin
                    or r["dtype"] != t["dtype"]
                    or r["shape"][1:] != t["shape"][1:]
                ):
                    raise ValueError(f"Sample does not cover whole leading rows of {key}")
            headers[key] = t
            cursor = end
        if cursor + len(raw) != meta["size"]:
            raise ValueError(f"Published file size mismatch for {file}")
        total += cursor
    if (
        total != index["metadata"]["total_size"]
        or headers.keys() != index["weight_map"].keys()
        or not lock["ranges"].keys() <= headers.keys()
    ):
        raise ValueError("Index coverage mismatch")

    pattern = config["hybrid_layer_pattern"]
    # The checkpoint stores a mixer and its following FFN at the mixer's index.
    layers = [f"layers.{i - 1}" for i, kind in enumerate(pattern) if kind == "E"]
    layers.append("mtp_layers.0")
    routed = set()
    up, down = projections(model)
    for layer in layers:
        for expert in range(up.experts):
            for part, p in (("w1", up), ("w2", down)):
                for suffix, shape in (("weight", p.weight_shape), ("weight_scale", p.scale_shape)):
                    key = f"{layer}.experts.{expert}.{part}.{suffix}"
                    if headers[key]["dtype"] != "U8" or tuple(headers[key]["shape"]) != shape[1:]:
                        raise ValueError(f"Invalid packed layout for {key}")
                    routed.add(key)
    if routed != {k for k in headers if ".experts." in k}:
        raise ValueError("Unexpected routed weights")
    scaled_groups = 0
    for k, t in headers.items():
        if k.endswith(".qscale_weight"):
            w = headers[k.removesuffix(".qscale_weight") + ".weight"]
            n, g = t["shape"]
            if t["dtype"] != "F32" or w["dtype"] != "BF16" or [n, 32 * g] != w["shape"]:
                raise ValueError(f"Invalid MXFP8 scale layout for {k}")
            scaled_groups += n * g
    if "cases" in lock:
        ids = {e for step in lock["cases"] for e in step["experts"]}
        expected = {
            k
            for k in headers
            if k.startswith("mtp_")
            and ".indexer." not in k
            and (".experts." not in k or int(k.split(".")[3]) in ids)
        }
        for key in ("tok_embeddings.weight", "output.weight"):
            if lock["ranges"][key]["shape"] != [1024, config["dim"]]:
                raise ValueError("Unexpected draft vocabulary")
    else:
        expected = {
            k
            for k in headers
            if k.startswith(("layers.0.", "layers.5."))
            and (".experts." not in k or int(k.split(".")[3]) in lock["experts"])
        }
    if any(
        k not in lock["ranges"] or lock["ranges"][k]["length"] != byte_count(headers[k]) for k in expected
    ):
        raise ValueError("Incomplete block sample")
    additional = 0
    for key, t in headers.items():
        if key in ("tok_embeddings.weight", "output.weight"):
            axis = 0
        elif ".ffn.ffn." in key or ".shared_experts." in key:
            axis = 0 if ".w1." in key else 1
        else:
            continue
        if t["shape"][axis] % 8:
            raise ValueError(f"Unaligned 8-way split in {key}")
        additional += byte_count(t)
    return dict(
        tensors=len(headers),
        tensor_bytes=total,
        header_bytes=model["weight_bytes"] - total,
        vocabulary_and_ffn_bytes=additional,
        routed_bytes=sum(byte_count(headers[k]) for k in routed),
        draft_bytes=sum(byte_count(v) for k, v in headers.items() if k.startswith("mtp_")),
        scaled_matrices=sum(k.endswith(".qscale_weight") for k in headers),
        mxfp8_bytes=scaled_groups * 33,
        mxfp8_saved_bytes=scaled_groups * 35,
        routed_matrices=len(routed) // 2,
    )


def capacity(model, context, dies, *, additional=0):
    """Conservative replication scenario, excluding scratch, allocator and runtime."""
    c = model["config"]
    if type(context) is not int or not 1 <= context <= c["max_position_embeddings"]:
        raise ValueError("Invalid context")
    up, down = projections(model, dies)
    pattern, gdp = c["hybrid_layer_pattern"], c["gdp"]
    local = (pattern.count("E") + c["mtp"]["n_layers"]) * sum(
        math.prod(shape) for p in (up, down) for shape in (p.weight_shape, p.scale_shape)
    )
    if (
        type(additional) is not int
        or additional < 0
        or additional % dies
        or additional + local * dies > model["weight_bytes"]
    ):
        raise ValueError("Invalid additional sharded bytes")
    weights = model["weight_bytes"] - (dies - 1) * (local + additional // dies)
    # FP32 snapshots for each draft acceptance length, plus the convolution tail and lookahead.
    k, v, steps = gdp["qk_head_dim"], gdp["v_head_dim"], gdp["num_householder"]
    depth = c["mtp"]["depth"]
    state = (
        pattern.count("M")
        * gdp["n_v_heads"]
        * ((1 + depth) * 4 * k * v + 2 * (gdp["conv_kernel_size"] - 1 + depth) * (k + steps * (k + v)))
    )
    # One FP32 scale per 128 FP8 values. MTP has a separate BF16 KV cache.
    index = c["dsa"]["head_dim"] + 4
    cache = context * (pattern.count("*") * (528 + index) + c["mtp"]["n_layers"] * (1024 + index))
    return dict(
        dies=dies,
        context=context,
        weights=weights,
        state=state,
        cache=cache,
        split_vocabulary_and_ffn=bool(additional),
        remaining=(64 << 30) - weights - state - cache,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=MISTRAL5)
    parser.add_argument("root", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--samples", action="store_true", help="Include pinned layer and prefix tensors")
    group.add_argument("--draft", action="store_true", help="Include the bounded three-step draft fixture")
    parser.add_argument("--fetch-cap-bytes", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    model, lock = fixture(args.name, draft=args.draft)
    samples = args.samples or args.draft
    stage(args.root, lock, samples, args.fetch_cap_bytes)
    stats = audit(args.root, model, lock)
    result = dict(
        model=lock["id"],
        revision=lock["revision"],
        device_execution=False,
        verified_bytes=sum(f[3] for f in files(lock, samples)),
        audit=stats,
        per_die=[
            capacity(model, ctx, tp, additional=extra)
            for ctx in (8192, 262144, 1048576)
            for tp in (1, 2, 4, 8)
            for extra in (0, stats["vocabulary_and_ffn_bytes"])
        ],
    )
    if args.output:
        save(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
