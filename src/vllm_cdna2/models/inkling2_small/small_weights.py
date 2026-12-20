"""Offline Small checkpoint verification and optional bounded metadata staging."""

import argparse
import json
import struct
from pathlib import Path
from urllib.request import urlopen

from vllm_cdna2.catalog import DATA, git_blob_id, models
from vllm_cdna2.io import read, sha
from vllm_cdna2.layouts import SMALL, check_shard, small_snapshot, unique
from vllm_cdna2.models.inkling2.precision import expert_formats
from vllm_cdna2.samples import Budget, read_range

SHARDS = {f"model-{i:05}-of-00024.safetensors" for i in range(1, 25)}
METADATA = {"config.json", "hf_quant_config.json", "model.safetensors.index.json"}


def lock(kind="small"):
    entry = read(DATA / "small.lock.json")[kind]
    if kind == "small":
        model = models()[SMALL]
        if (
            entry["id"] != SMALL
            or entry["revision"] != model["revision"]
            or {n for n in entry["files"] if n.endswith(".safetensors")} != SHARDS
        ):
            raise ValueError("Small revision or shard set changed")
    return entry


def verify_file(path, expected):
    if not path.is_file() or path.stat().st_size != expected["size"]:
        raise ValueError(f"Missing or wrong size: {path.name}")
    if "sha256" in expected:
        valid = sha(path) == expected["sha256"]
    else:
        valid = git_blob_id(path.read_bytes()) == expected["git_blob"]
    if not valid:
        raise ValueError(f"Digest mismatch: {path.name}")


def verify(root, kind="small"):
    root = Path(root)
    pin = lock(kind)
    files = pin["files"]
    # Fail quickly on incomplete local snapshots before hashing large shards.
    for name, meta in files.items():
        if not (root / name).is_file() or (root / name).stat().st_size != meta["size"]:
            raise ValueError(f"Missing or wrong size: {name}")
    allowed = {name for name in files if name.endswith(".safetensors")} | {"mtp.safetensors"}
    if any(p.name not in allowed for p in root.glob("*.safetensors")):
        raise ValueError("Unexpected safetensors file")
    for name, meta in files.items():
        verify_file(root / name, meta)
    if kind == "small":
        result = small_snapshot(root)
    else:
        cfg = read(root / "config.json")
        formats = expert_formats(read(root / "hf_quant_config.json"), 12)
        if (
            cfg["architectures"] != ["Inkling2ForConditionalGeneration"]
            or formats != ("nvfp4",) * 6 + ("mxfp8",) * 6
        ):
            raise ValueError("Expected the tiny non-looped mixed checkpoint")
        result = dict(shards=1, formats=formats)
    return dict(
        result,
        model=pin["id"],
        revision=pin["revision"],
        files_verified=len(files),
        payload_authenticated=True,
        draft_verified=False,
    )


def fetch_headers(root):
    """Read only the 8-byte length and header for each of the 24 shards."""
    pin = lock()
    base = f"https://huggingface.co/{SMALL}/resolve/{pin['revision']}/"
    root.mkdir(parents=True, exist_ok=False)
    budget = Budget(1 << 20)
    for name in sorted(METADATA | SHARDS):
        size = pin["files"][name]["size"]
        if name in METADATA:
            budget.reserve(size)
            with urlopen(base + name, timeout=30) as response:
                data = response.read(size + 1)
            if len(data) != size:
                raise ValueError("Unexpected metadata size")
            (root / name).write_bytes(data)
            verify_file(root / name, pin["files"][name])
        else:
            first = read_range(base + name, 0, 7, size, budget)
            (length,) = struct.unpack("<Q", first)
            if not 0 < length <= 131064:
                raise ValueError("Oversized shard header")
            header = read_range(base + name, 8, length + 7, size, budget)
            (root / (name + ".hdr")).write_bytes(first + header)


def placement(name):
    """Classify this revision's text tensors under the stock TP8 plugin."""
    if name.startswith("model.visual."):
        return "vision_skipped"
    if not name.startswith("model.llm."):
        raise ValueError(f"Unknown tensor {name}")
    if (
        ".attn_res." in name
        or ".mlp.gate." in name
        or name.endswith(
            (
                "_outer_scale_denominator",
                "_norm.weight",
                ".norm.weight",
                ".attn_sconv.weight",
                ".mlp_sconv.weight",
                ".rel_logits_proj.proj",
            )
        )
    ):
        return "replicated"
    if (
        ".mlp.experts." in name
        or ".attn." in name
        or name in ("model.llm.embed.weight", "model.llm.unembed.weight")
    ):
        return "sharded"
    raise ValueError(f"Unknown TP8 placement: {name}")


def inspect_headers(root):
    pin = lock()
    for name in METADATA:
        verify_file(root / name, pin["files"][name])
    cfg = read(root / "config.json")
    if any(cfg.get(k) != v for k, v in models()[SMALL]["config"].items()):
        raise ValueError("Small config differs from model lock")
    if expert_formats(read(root / "hf_quant_config.json"), 48) != ("nvfp4",) * 40 + ("mxfp8",) * 8:
        raise ValueError("Small precision boundary changed")
    index = json.loads((root / "model.safetensors.index.json").read_bytes(), object_pairs_hook=unique)
    mapping = index["weight_map"]
    if set(mapping.values()) != SHARDS:
        raise ValueError("Missing or extra shards")
    sizes = dict(sharded=0, replicated=0, vision_skipped=0)
    for name in sorted(SHARDS):
        entry = pin["files"][name]
        path = root / (name + ".hdr")
        if path.stat().st_size > 131072 or sha(path) != entry["header_sha256"]:
            raise ValueError(f"Untrusted header: {name}")
        header = check_shard(
            path, {k for k, v in mapping.items() if v == name}, header_only_size=entry["size"]
        )
        for key, tensor in header.items():
            lo, hi = tensor["data_offsets"]
            role = placement(key)
            if role == "sharded" and (hi - lo) % 8:
                raise ValueError(f"Uneven TP8 shard: {key}")
            sizes[role] += hi - lo
    if sum(sizes.values()) != index["metadata"]["total_size"]:
        raise ValueError("Tensor bytes disagree with the index")
    # QKVR packs 1,638 query and 256 KV rows and pads to a multiple of 8.
    padding = 48 * 2 * 4608 * 2
    return dict(
        model=SMALL,
        revision=pin["revision"],
        shards=len(SHARDS),
        checkpoint_bytes=sum(pin["files"][n]["size"] for n in SHARDS),
        tensors=len(mapping),
        tensor_bytes=sizes,
        qkvr_padding_per_die=padding,
        text_weight_bytes_per_die=sizes["sharded"] // 8 + sizes["replicated"] + padding,
        payload_authenticated=False,
        measured=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fetch-headers", type=Path)
    mode.add_argument("--headers", type=Path)
    mode.add_argument("--verify", type=Path)
    mode.add_argument("--tiny", type=Path)
    args = parser.parse_args()
    if args.fetch_headers:
        fetch_headers(args.fetch_headers)
    if args.fetch_headers or args.headers:
        result = inspect_headers(args.fetch_headers or args.headers)
    else:
        result = verify(args.tiny or args.verify, "tiny" if args.tiny else "small")
    print(json.dumps(result, indent=2))
