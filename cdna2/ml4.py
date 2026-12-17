"""Mistral Large 4 component fixtures only. Explicit, bounded, pinned reads."""
import argparse
import hashlib
from pathlib import Path

from .io import read
from .models import DATA, models
from .packed import Projection
from .samples import Budget, read_range

MODEL = "amd/Mistral-Large-4-1T-A52B-Quark-MXFP4"
LOCK = DATA/"ml4-mxfp4.lock.json"
LAYERS = (1, 71)
EXPERTS = (0, 127)
WIDTH = 6144
ROWS = 32
TOTAL = 1_253_376


def shapes():
    """Single-device test geometries. TP16 here means one intermediate slice."""
    for split in (1, 16):
        k = WIDTH // split
        yield split, "w13", Projection("quark_mxfp4", 128, 2*k, WIDTH, 4)
        yield split, "w2", Projection("quark_mxfp4", 128, WIDTH, k, 1)


def plan():
    pin = models()[MODEL]
    lock = read(LOCK)
    expected = {f"{l}.experts.{e}.w{p}.{key}": ROWS*WIDTH//pack
                for l in LAYERS for e in EXPERTS for p in (1, 2, 3)
                for key, pack in (("weight", 2), ("weight_scale", 32))}
    if (lock["model"] != MODEL or lock["revision"] != pin["revision"]
            or set(lock["ranges"]) != set(expected) or sum(expected.values()) != TOTAL):
        raise ValueError("Unexpected Mistral sample lock")
    for name, entry in lock["ranges"].items():
        file = f"consolidated-{entry['shard']:05}-of-00054.safetensors"
        size = lock["files"][file]
        if (entry["length"] != expected[name] or not 0 <= entry["offset"] <= size - expected[name]):
            raise ValueError("Invalid Mistral sample range")
        yield name, entry, f"https://huggingface.co/{MODEL}/resolve/{pin['revision']}/{file}", size


def verify(data, entry):
    if len(data) != entry["length"] or hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise ValueError("Mistral range length or SHA-256 mismatch")
    return data


def fetch(root, cap):
    if type(cap) is not int or cap < TOTAL:
        raise ValueError(f"Need a sample budget of {TOTAL} bytes")
    budget = Budget(TOTAL)
    jobs = list(plan())
    root.mkdir(parents=True, exist_ok=True)
    for name, entry, url, size in jobs:
        path = root/(name+".bin")
        if path.exists():
            verify(path.read_bytes(), entry)
            continue
        start = entry["offset"]
        data = read_range(url, start, start + entry["length"] - 1, size, budget)
        verify(data, entry)
        with path.open("xb") as f:
            f.write(data)


def samples(root):
    """Yield pinned full-K rows with their native E8M0 scales."""
    content = {name: verify((root/(name+".bin")).read_bytes(), entry)
               for name, entry, _, _ in plan()}
    for layer in LAYERS:
        for proj, parts in (("w13", (1, 3)), ("w2", (2,))):
            names = [f"{layer}.experts.{e}.w{part}" for e in EXPERTS for part in parts]
            p = Projection("quark_mxfp4", len(EXPERTS), ROWS*len(parts), WIDTH, 4 if proj == "w13" else 1)
            yield dict(layer=layer, name=proj, projection=p,
                       weight=b"".join(content[n+".weight"] for n in names),
                       scales=b"".join(content[n+".weight_scale"] for n in names))


def bank(row, device="cpu"):
    import torch
    from . import quark

    p = row["projection"]

    def tensor(key, shape):
        return torch.frombuffer(bytearray(row[key]), dtype=torch.uint8).view(shape).to(device)

    if p.fmt != "quark_mxfp4":
        raise ValueError("Unknown Mistral projection")
    return quark.Bank(tensor("weight", p.weight_shape), tensor("scales", p.scale_shape))


def activate(pairs):
    """Contiguous gate then up. Keep the device control's SiLU implementation."""
    import torch

    if pairs.is_cuda:
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation, apply_moe_activation
        y = pairs.new_empty((len(pairs), pairs.shape[1] // 2))
        apply_moe_activation(MoEActivation.SILU, y, pairs)
        return y
    gate, up = pairs.chunk(2, dim=-1)
    return (torch.nn.functional.silu(gate.float()) * up.float()).bfloat16()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--fetch-cap-bytes", type=int, help="Enable network reads up to the sample budget")
    args = parser.parse_args()
    if args.fetch_cap_bytes is not None:
        fetch(args.directory, args.fetch_cap_bytes)
    for row in samples(args.directory):
        print(row["layer"], row["name"], row["projection"])
