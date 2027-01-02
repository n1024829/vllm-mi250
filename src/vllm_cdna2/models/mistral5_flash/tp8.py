"""CPU layout and FP32 collective rehearsal for one resident Flash replica."""

import argparse
import json
from pathlib import Path

import torch

from vllm_cdna2.models.mistral5 import mistral5 as fixtures
from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5 import mistral5_fast as fast
from vllm_cdna2.models.mistral5 import mistral5_store as store

RANKS = 8


def axis(key, shape):
    """Split intermediate dimensions, preserving all expert IDs and MXFP4 groups."""
    if key in store.VOCAB:
        dim = 0
    elif any(s in "." + key for s in (".experts.", ".shared_experts.", ".ffn.ffn.")):
        if ".w1." in key:
            dim = 0
        elif ".w2." in key:
            dim = 1
        else:
            raise ValueError(f"Unknown Flash projection {key}")
    else:
        return None
    if len(shape) != 2 or min(shape) <= 0 or shape[dim] % RANKS:
        raise ValueError(f"Uneven TP8 split for {key}")
    if ".experts." in "." + key and key.endswith(".weight") and shape[1] % (16 * (RANKS if dim else 1)):
        raise ValueError(f"Split inside a packed MXFP4 group for {key}")
    return dim


def shard(key, tensor, rank):
    """Read one CPU rank from a mapped publisher tensor. Replicas share storage."""
    if type(rank) is not int or rank not in range(RANKS) or tensor.device.type != "cpu":
        raise ValueError("Expected a CPU tensor and a valid TP8 rank")
    dim = axis(key, tensor.shape)
    if dim is None:
        return tensor
    width = tensor.size(dim) // RANKS
    return tensor.narrow(dim, rank * width, width).contiguous()


def roundtrip(weights):
    """Verify every staged draft tensor bytewise without assembling eight full models."""
    totals = [0] * RANKS
    for name, weight in weights.items():
        dim = axis(name, weight.shape)
        parts = [shard(name, weight, r) for r in range(RANKS)]
        for rank, part in enumerate(parts):
            totals[rank] += part.nbytes
        if dim is not None:
            joined = torch.cat(parts, dim=dim)
            if not torch.equal(joined.view(torch.uint8), weight.view(torch.uint8)):
                raise ValueError(f"TP8 reconstruction failed for {name}")
            del joined
        elif any(part is not weight for part in parts):
            raise ValueError(f"Expected replica of {name}")
    if len(set(totals)) != 1:
        raise ValueError("Unbalanced draft shards")
    return dict(tensors=len(weights), payload=sum(t.nbytes for t in weights.values()), rank_bytes=totals[0])


def plan(root):
    model, lock, entries = store.inventory(root, "flash")
    stats = fixtures.audit(root, model, lock)
    split = [v for k, v in entries.items() if axis(k, v["shape"]) is not None]
    sharded = sum(t["length"] for t in split)
    additional = stats["vocabulary_and_ffn_bytes"]
    if sharded != stats["routed_bytes"] + additional:
        raise ValueError("TP8 split disagrees with audited checkpoint")
    weights = model["weight_bytes"] - sharded + sharded // RANKS
    return dict(
        tensors=len(entries),
        split=len(split),
        weights=weights,
        headers=stats["header_bytes"],
        scenarios=capacity(model, additional, weights),
    )


def capacity(model, additional, weights):
    """Equal-length requests on every rank. Reserve the last three rows of each allocated window for MTP."""
    cfg = model["config"]
    rows = []
    for window in (8192, 32768, 131072, 262144, 524288, cfg["max_position_embeddings"]):
        budget = fixtures.capacity(model, window, RANKS, additional=additional)
        if weights != budget["weights"]:
            raise ValueError("TP8 weight accounting mismatch")
        per_request = budget["state"] + budget["cache"]
        rows.append(
            dict(
                context=window - cfg["mtp"]["depth"],
                allocated=window,
                state=budget["state"],
                cache=budget["cache"],
                requests={
                    str(gib): max(0, (((64 - gib) << 30) - weights) // per_request) for gib in (4, 8, 12)
                },
            )
        )
    return rows


def reductions(parts):
    """Compare two FP32 reduction orders. Neither predicts the selected RCCL algorithm."""
    if len(parts) != RANKS or any(x.dtype != torch.float32 or x.shape != parts[0].shape for x in parts):
        raise ValueError("Expected eight equal FP32 contributions")
    serial = sum(parts[1:], parts[0])
    tree = parts
    while len(tree) > 1:
        tree = [a + b for a, b in zip(tree[::2], tree[1::2], strict=True)]
    return serial, tree[0]


def projection(x, name, weight, scale=None):
    """Return one full result and two rank reconstructions before the BF16 store."""
    key = name + ".weight"
    dim = axis(key, weight.shape)
    if dim is None or x.ndim != 2 or x.size(0) != 1:
        raise ValueError("Expected one row and a sharded projection")

    packed = ".experts." in "." + key
    if (
        packed != (scale is not None)
        or (not packed and weight.dtype != cpu.BF)
        or x.dtype != cpu.BF
        or x.size(1) != weight.size(1) * (2 if packed else 1)
    ):
        raise ValueError("Incompatible projection precision or width")

    def dot(row, w, s):
        if s is not None:
            if (
                w.dtype != torch.uint8
                or s.dtype != torch.uint8
                or s.ndim != 2
                or w.shape != (len(s), 16 * s.size(1))
                or (s == 255).any()
            ):
                raise ValueError("Invalid rank-local MXFP4 layout")
            w = fast._decode_pairs(w, s)
        return (w.float() @ row[0].float())[None, :]

    full = dot(x, weight, scale)
    parts = []
    for rank in range(RANKS):
        w = shard(key, weight, rank)
        s = None if scale is None else shard(name + ".weight_scale", scale, rank)
        local = x if dim == 0 else x.chunk(RANKS, -1)[rank]
        parts.append(dot(local, w, s))
    if dim == 0:
        gathered = torch.cat(parts, dim=1)
        if not torch.equal(gathered, full):
            raise ValueError("Changed TP8 column projection")
        return full, gathered, gathered
    serial, tree = reductions(parts)
    return full, serial, tree


def expert(x, expert_id, up, down, limit):
    """MX inputs are group-local, so each rank can clamp and requantize its own W1 rows."""
    prefix = f"experts.{expert_id}."
    first, gathered, _ = projection(cpu.mx_input(x), prefix + "w1", *up)
    inner = cpu.mx_input(cpu.activate(first.to(cpu.BF), limit, routed=True))
    local = torch.cat(
        [
            cpu.mx_input(cpu.activate(part.to(cpu.BF), limit, routed=True))
            for part in gathered.chunk(RANKS, 1)
        ],
        1,
    )
    if not torch.equal(inner, local):
        raise ValueError("Changed TP8 expert activation")
    return projection(local, prefix + "w2", *down)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    layout = plan(args.root)
    _, weights, _ = store.load(args.root, "flash")
    print(json.dumps(dict(layout=layout, draft=roundtrip(weights))))
