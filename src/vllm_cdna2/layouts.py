"""Checkpoint-specific metadata gates. Never materialise full tensors here."""

import json
import math
import struct
from pathlib import Path

from vllm_cdna2.catalog import git_blob_id, models
from vllm_cdna2.io import read
from vllm_cdna2.models.inkling2.precision import expert_formats

SMALL = "thinkingmachines/Inkling-2-Small"
ERGO = "Amazon-FMR/Ergo"
GIB = 1 << 30


def ergo(config, source):
    pinned = models()[ERGO]
    if (
        config != pinned["config"]
        or config["quantization_config"] != {"quant_method": "mxfp4"}
        or source["model"] != ERGO
        or source["revision"] != pinned["revision"]
        or source["format"] != "mxfp4"
        or source["file"] != "model-00003-of-00065.safetensors"
    ):
        raise ValueError("Unverified Ergo configuration, source or format")
    shapes = {
        "up_proj": ("U8", [256, 4096, 8192 // 2]),
        "up_proj_scale": ("U8", [256, 4096, 8192 // 32]),
        "down_proj": ("U8", [256, 8192, 4096 // 2]),
        "down_proj_scale": ("U8", [256, 8192, 4096 // 32]),
        "expert_output_norm.scale": ("F32", [256, 8192]),
        "gate_kernel": ("BF16", [8192, 256]),
        "router_bias": ("F32", [256]),
        "shared_up_proj": ("BF16", [8192, 8192]),
        "shared_down_proj": ("BF16", [8192, 8192]),
        "shared_expert_output_norm.scale": ("F32", [8192]),
    }
    expected = {"layers.1.feed_forward." + k: v for k, v in shapes.items()}
    for t in source["tensors"]:
        if (
            expected.pop(t["tensor"], None) != (t["dtype"], t["shape"])
            or t["tensor_bytes"] != math.prod(t["shape"]) * {"U8": 1, "BF16": 2, "F32": 4}[t["dtype"]]
        ):
            raise ValueError("Unexpected Ergo tensor, packing or scale block")
    if expected:
        raise ValueError("Missing Ergo tensors")
    return dict(scope="component", activation_verified=False, serving=False, block=32, packing=2)


def ownership(rank, tp, experts):
    if type(rank) is not int or type(tp) is not int or tp != 8 or not 0 <= rank < tp:
        raise ValueError("Expected a valid TP8 rank")
    start = 48 * rank
    if list(experts) != list(range(start, start + 48)):
        raise ValueError("Missing, duplicate or out-of-range expert")
    return {i: i - start for i in range(start, start + 48)}


def estimate(sequences=16, length=4096, workspace=2 * GIB, communication=GIB, fragmentation=0.10):
    total = models()[SMALL]["weight_bytes"]
    if total != 393480084520 or not (1 <= sequences <= 16 and 1 <= length <= 4096):
        raise ValueError("Unexpected snapshot or scheduler limits")
    elements = 48 * 4608 * (4608 + 2304)
    packed = elements * (40 // 2 + 8)
    scales = elements // 16 * 40 + elements // 32 * 8 + 40 * 2 * 48 * 4
    den = 40 * 2 * 4
    router = 48 * 384 * (4608 * 2 + 4)
    other = total - 8 * (packed + scales) - router - den
    # Two explicit bounds for unclassified dense and vision tensors. One extra local W13 copy.
    ranks = []
    for rank in range(8):
        costs = dict(
            packed=packed,
            scales=scales,
            replicated=router + den,
            transient=48 * 4608 * 4608,
            workspace=workspace,
            communication=communication,
            kv=sequences * length * 48 * 2 * 128 * 2,
        )
        minimum = sum(costs.values()) + math.ceil(other / 8)
        maximum = sum(costs.values()) + other
        ranks.append(
            dict(
                rank=rank,
                **costs,
                dense_sharded=math.ceil(other / 8),
                dense_replicated=other,
                fragmentation=math.ceil(maximum * fragmentation),
                low=math.ceil(minimum * (1 + fragmentation)),
                high=math.ceil(maximum * (1 + fragmentation)),
            )
        )
    return dict(
        weight_bytes=total,
        publisher_aggregate_minimum=500_000_000_000,
        ranks=ranks,
        worst=[r["rank"] for r in ranks if r["high"] == max(v["high"] for v in ranks)],
        measured=False,
    )


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate metadata key")
    return result


def check_shard(path, names, *, header_only_size=None):
    with path.open("rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        if not 0 < length <= 4 << 20:
            raise ValueError("Invalid header length")
        header = json.loads(f.read(length), object_pairs_hook=unique)
        header.pop("__metadata__", None)
        if set(header) != names:
            raise ValueError("Shard contents disagree with pinned index")
        end = 0
        for name, t in sorted(header.items(), key=lambda item: item[1]["data_offsets"]):
            a, b = t["data_offsets"]
            size = {"U8": 1, "F8_E4M3": 1, "BF16": 2, "F32": 4, "I64": 8}.get(t["dtype"])
            if not size or a != end or b <= a or b - a != math.prod(t["shape"]) * size:
                raise ValueError(f"Invalid tensor extent {name}")
            end = b
        size = path.stat().st_size
        if header_only_size is not None:
            if size != f.tell():
                raise ValueError("Expected a standalone header")
            size = header_only_size
        if f.tell() + end != size:
            raise ValueError("Truncated or extended payload")
        return header


def small_snapshot(root):
    root = Path(root)
    lock = models()[SMALL]
    config = read(root / "config.json")
    if any(config.get(k) != v for k, v in lock["config"].items()):
        raise ValueError("Small configuration mismatch")
    for asset in lock["assets"]:
        if asset["name"] in ("hf_quant_config.json", "model.safetensors.index.json"):
            if git_blob_id((root / asset["name"]).read_bytes()) != asset["git_blob"]:
                raise ValueError("Untrusted Small index or sidecar")
    if expert_formats(read(root / "hf_quant_config.json"), 48) != ("nvfp4",) * 40 + ("mxfp8",) * 8:
        raise ValueError("Wrong Small precision boundary")
    index = json.loads((root / "model.safetensors.index.json").read_bytes(), object_pairs_hook=unique)
    mapping = index["weight_map"]
    files = set(mapping.values())
    if files != {f"model-{i:05}-of-00024.safetensors" for i in range(1, 25)}:
        raise ValueError("Missing or unexpected Small shard")
    headers = {}
    for name in files:
        headers.update(check_shard(root / name, {k for k, v in mapping.items() if v == name}))
    for i in range(48):
        for proj, k in (("w13", 4608), ("w2", 2304)):
            base = f"model.llm.layers.{i}.mlp.experts.{proj}_weight"
            required = {
                "": ("U8" if i < 40 else "F8_E4M3", [384, 4608, k // (2 if i < 40 else 1)]),
                "_scale": ("F8_E4M3" if i < 40 else "U8", [384, 4608, k // (16 if i < 40 else 32)]),
            }
            if i < 40:
                required.update(_amax=("F32", [384]), _outer_scale_denominator=("F32", [1]))
            for suffix, layout in required.items():
                t = headers[base + suffix]
                if (t["dtype"], t["shape"]) != layout:
                    raise ValueError("Small expert or scale layout changed")
    return dict(shards=len(files), tensors=len(headers), payload_authenticated=False)


def rank_evidence(model):
    """Called on each live TP8 worker through LLM.apply_model."""
    import torch
    from vllm.distributed import get_tensor_model_parallel_rank, tensor_model_parallel_all_reduce

    from vllm_cdna2.models.inkling2.backend.moe import Cdna2MoE

    rank = get_tensor_model_parallel_rank()
    layers = [m for m in model.modules() if isinstance(m, Cdna2MoE)]
    if len(layers) != 48:
        raise ValueError("Unexpected Small expert dispatch")
    for layer in layers:
        if layer.experts.ep_rank != rank or layer.experts.num_experts != 48:
            raise ValueError("Unexpected TP8 ownership")
        mapping = layer.expert_map.tolist()
        if len(mapping) != 384 or ownership(rank, 8, [i for i, x in enumerate(mapping) if x >= 0]) != {
            i: x for i, x in enumerate(mapping) if x >= 0
        }:
            raise ValueError("Invalid live TP8 expert map")
    value = torch.tensor([rank + 1.0], dtype=torch.bfloat16, device="cuda")
    total = tensor_model_parallel_all_reduce(value).item()
    if total != 36:
        raise ValueError("Incorrect TP8 sum")
    return dict(
        rank=rank,
        sum=total,
        layers=len(layers),
        device=torch.cuda.get_device_name(),
        free=torch.cuda.mem_get_info()[0],
        max_allocated=torch.cuda.max_memory_allocated(),
        max_reserved=torch.cuda.max_memory_reserved(),
    )


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--snapshot")
    args = cli.parse_args()
    if args.snapshot:
        print(small_snapshot(args.snapshot))
    print(json.dumps(estimate()))
