"""Mistral Large 4 component fixtures only. Explicit, bounded, pinned reads."""
import argparse
import hashlib
import math
from pathlib import Path
import struct

from .io import read
from .models import DATA, models
from .packed import Projection
from .samples import Budget, read_range

MODEL = "amd/Mistral-Large-4-1T-A52B-Quark-MXFP4"
NV_MODEL = "mistralai/Mistral-Large-4-1T-A52B-NVFP4"
DEFAULT = "mxfp4"
MODELS = {DEFAULT: MODEL, "nvfp4": NV_MODEL}
LOCKS = {DEFAULT: DATA/"ml4-mxfp4.lock.json", "nvfp4": DATA/"ml4.lock.json"}
FORMATS = {DEFAULT: "quark_mxfp4", "nvfp4": "modelopt_nvfp4"}
LAYERS = (1, 71)
EXPERTS = (0, 127)
WIDTH = 6144
ROWS = 32
TOTAL = 1_253_376
NV_TOTAL = 1_333_248
EXTRA_TOTAL = 211_968


def shapes(fmt=DEFAULT):
    """Single-device test geometries. TP16 here means one intermediate slice."""
    for split in (1, 16):
        k = WIDTH // split
        yield split, "w13", Projection(FORMATS[fmt], 128, 2*k, WIDTH, 4)
        yield split, "w2", Projection(FORMATS[fmt], 128, WIDTH, k, 1)


def plan(fmt=DEFAULT):
    model = MODELS[fmt]
    pin = models()[model]
    lock = read(LOCKS[fmt])
    nv = fmt == "nvfp4"
    expected = {f"{l}.scalars": 3072 for l in LAYERS} if nv else {}
    expected.update({f"{l}.experts.{e}.w{p}.{key}": ROWS*WIDTH//pack
                     for l in LAYERS for e in EXPERTS for p in (1, 2, 3)
                     for key, pack in (("weight", 2), ("weight_scale", 16 if nv else 32))})
    if (lock["model"] != model or lock["revision"] != pin["revision"]
            or set(lock["ranges"]) != set(expected) or sum(expected.values()) != (NV_TOTAL if nv else TOTAL)):
        raise ValueError("Unexpected Mistral sample lock")
    for name, entry in lock["ranges"].items():
        file = f"consolidated-{entry['shard']:05}-of-{32 if nv else 54:05}.safetensors"
        size = lock["files"][file]
        if (entry["length"] != expected[name] or not 0 <= entry["offset"] <= size - expected[name]):
            raise ValueError("Invalid Mistral sample range")
        yield name, entry, f"https://huggingface.co/{model}/resolve/{pin['revision']}/{file}", size


def verify(data, entry):
    if len(data) != entry["length"] or hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise ValueError("Mistral range length or SHA-256 mismatch")
    return data


def calibration_plan():
    """Additional scalar-only ranges, independent of the MI210 row fixtures."""
    lock = read(DATA/"ml4-calibration.lock.json")
    scalar = next(job for job in plan("nvfp4") if job[0] == "1.scalars")
    _, _, url, size = scalar
    if (lock["model"] != NV_MODEL or lock["revision"] != models()[NV_MODEL]["revision"]
            or lock["size"] != size or lock["shard"] != url.rsplit("/", 1)[1]
            or set(lock["ranges"]) != {str(i) for i in range(1, 72) if i not in LAYERS}):
        raise ValueError("Unexpected Mistral calibration lock")
    for layer, entry in lock["ranges"].items():
        if entry["length"] != 3072 or not 0 <= entry["offset"] <= size - 3072:
            raise ValueError("Invalid calibration range")
        yield layer + ".scalars", entry, url, size


def fetch(root, cap, *, fmt=DEFAULT, extra=False):
    if extra and fmt != "nvfp4":
        raise ValueError("Only NVFP4 uses calibration scalars")
    total = EXTRA_TOTAL if extra else NV_TOTAL if fmt == "nvfp4" else TOTAL
    if type(cap) is not int or cap < total:
        raise ValueError(f"Need a sample budget of {total} bytes")
    budget = Budget(total)
    jobs = list(calibration_plan() if extra else plan(fmt))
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


def calibration(data):
    """The pinned contiguous scalar range is lexically sorted by tensor name."""
    values = struct.unpack("<768f", data)
    if not all(math.isfinite(t) and t > 0 for t in values):
        raise ValueError("Invalid ModelOpt calibration")
    result = {}
    for i, e in enumerate(sorted(range(128), key=str)):
        for j in (1, 2, 3):
            k = i*6 + (j-1)*2
            result[e, j] = values[k:k+2]  # input_scale, weight_scale_2
        if result[e, 1] != result[e, 3]:
            raise ValueError("Gate/up scale mismatch")
    if any(len({result[e, j][0] for e in range(128)}) != 1 for j in (1, 2)):
        raise ValueError("Different calibrated input scales")
    return result


def audit_calibration(root, extra):
    layers = {}
    for directory, jobs in ((root, plan("nvfp4")), (extra, calibration_plan())):
        for name, entry, _, _ in jobs:
            if name.endswith(".scalars"):
                data = verify((directory/(name+".bin")).read_bytes(), entry)
                layers[int(name.split(".")[0])] = len(calibration(data)) // 3
    if set(layers) != set(range(1, 72)):
        raise ValueError("Missing routed layer")
    return dict(layers=len(layers), experts=sum(layers.values()), scalars=sum(layers.values())*6)


def samples(root, fmt=DEFAULT):
    """Yield the same full-K rows from each publisher, preserving native scales."""
    content = {name: verify((root/(name+".bin")).read_bytes(), entry)
               for name, entry, _, _ in plan(fmt)}
    for layer in LAYERS:
        factors = calibration(content[f"{layer}.scalars"]) if fmt == "nvfp4" else None
        for proj, parts in (("w13", (1, 3)), ("w2", (2,))):
            names = [f"{layer}.experts.{e}.w{part}" for e in EXPERTS for part in parts]
            p = Projection(FORMATS[fmt], len(EXPERTS), ROWS*len(parts), WIDTH, 4 if proj == "w13" else 1)
            row = dict(layer=layer, name=proj, projection=p,
                       weight=b"".join(content[n+".weight"] for n in names),
                       scales=b"".join(content[n+".weight_scale"] for n in names))
            if factors:
                row.update(globals=[factors[e, parts[0]][1] for e in EXPERTS],
                           input_scale=factors[0, parts[0]][0])
            yield row


def bank(row, device="cpu"):
    import torch
    from . import modelopt, quark

    p = row["projection"]

    def tensor(key, shape):
        return torch.frombuffer(bytearray(row[key]), dtype=torch.uint8).view(shape).to(device)

    w, s = tensor("weight", p.weight_shape), tensor("scales", p.scale_shape)
    if p.fmt == "quark_mxfp4":
        return quark.Bank(w, s)
    if p.fmt != "modelopt_nvfp4":
        raise ValueError("Unknown Mistral projection")
    return modelopt.Bank(w, s, torch.tensor(row["globals"], dtype=torch.float32, device=device),
                         torch.tensor([row["input_scale"]], dtype=torch.float32, device=device))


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


def routed(project, x, w13, w2, routing, gains, *, variant="lookup"):
    """Return the summed local routed branch only. Caller owns shared experts and collectives."""
    import torch

    if (not isinstance(gains, torch.Tensor) or gains.ndim != 2 or gains.shape[0] != len(x)
            or gains.device != x.device or gains.dtype != torch.float32 or not gains.is_contiguous()
            or not 0 < gains.shape[1] or w13.weight.shape[0] != w2.weight.shape[0]
            or w13.weight.shape[1] != w2.weight.shape[2] * 4 or w2.weight.shape[1] != x.shape[1]):
        raise ValueError("Incompatible routed expert banks or gains")
    pairs = project(x, w13, routing, gains.shape[1], variant=variant)
    down = project(activate(pairs), w2, routing, gains=gains.flatten(), variant=variant)
    return down.view(len(x), gains.shape[1], -1).sum(1, dtype=torch.float32).bfloat16()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--format", choices=MODELS, default=DEFAULT)
    parser.add_argument("--fetch-cap-bytes", type=int, help="Enable network reads up to the sample budget")
    parser.add_argument("--extra-calibration", type=Path, help="Also audit input and global scales in layers 2–70")
    parser.add_argument("--fetch-extra-cap-bytes", type=int, help="Enable bounded reads for the extra scalar audit")
    args = parser.parse_args()
    if args.extra_calibration is not None and args.format != "nvfp4":
        parser.error("--extra-calibration requires --format nvfp4")
    if args.fetch_extra_cap_bytes is not None and args.extra_calibration is None:
        parser.error("--fetch-extra-cap-bytes requires --extra-calibration")
    if args.fetch_cap_bytes is not None:
        fetch(args.directory, args.fetch_cap_bytes, fmt=args.format)
    for row in samples(args.directory, args.format):
        print(row["layer"], row["name"], row["projection"],
              *([row["input_scale"], row["globals"]] if args.format == "nvfp4" else []))
    if args.extra_calibration is not None:
        if args.fetch_extra_cap_bytes is not None:
            fetch(args.extra_calibration, args.fetch_extra_cap_bytes, fmt=args.format, extra=True)
        print(audit_calibration(args.directory, args.extra_calibration))
