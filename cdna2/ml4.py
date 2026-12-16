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

MODEL = "mistralai/Mistral-Large-4-1T-A52B-NVFP4"
LAYERS = (1, 71)
EXPERTS = (0, 127)
WIDTH = 6144
ROWS = 32
TOTAL = 1_333_248
EXTRA_TOTAL = 211_968


def shapes():
    """Single-device test geometries. TP16 here means one intermediate slice."""
    for split in (1, 16):
        k = WIDTH // split
        yield split, "w13", Projection("modelopt_nvfp4", 128, 2*k, WIDTH, 4)
        yield split, "w2", Projection("modelopt_nvfp4", 128, WIDTH, k, 1)


def plan():
    pin = models()[MODEL]
    lock = read(DATA/"ml4.lock.json")
    expected = {f"{l}.scalars": 3072 for l in LAYERS}
    expected.update({f"{l}.experts.{e}.w{p}.{key}": ROWS*WIDTH//pack
                     for l in LAYERS for e in EXPERTS for p in (1, 2, 3)
                     for key, pack in (("weight", 2), ("weight_scale", 16))})
    if (lock["model"] != MODEL or lock["revision"] != pin["revision"]
            or set(lock["ranges"]) != set(expected) or sum(expected.values()) != TOTAL):
        raise ValueError("Unexpected Mistral sample lock")
    for name, entry in lock["ranges"].items():
        file = f"consolidated-{entry['shard']:05}-of-00032.safetensors"
        size = lock["files"][file]
        if (entry["length"] != expected[name] or not 0 <= entry["offset"] <= size - expected[name]):
            raise ValueError("Invalid Mistral sample range")
        yield name, entry, f"https://huggingface.co/{MODEL}/resolve/{pin['revision']}/{file}", size


def verify(data, entry):
    if len(data) != entry["length"] or hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise ValueError("Mistral range length or SHA-256 mismatch")
    return data


def calibration_plan():
    """Additional scalar-only ranges, independent of the MI210 row fixtures."""
    lock = read(DATA/"ml4-calibration.lock.json")
    scalar = next(job for job in plan() if job[0] == "1.scalars")
    _, _, url, size = scalar
    if (lock["model"] != MODEL or lock["revision"] != models()[MODEL]["revision"]
            or lock["size"] != size or lock["shard"] != url.rsplit("/", 1)[1]
            or set(lock["ranges"]) != {str(i) for i in range(1, 72) if i not in LAYERS}):
        raise ValueError("Unexpected Mistral calibration lock")
    for layer, entry in lock["ranges"].items():
        if entry["length"] != 3072 or not 0 <= entry["offset"] <= size - 3072:
            raise ValueError("Invalid calibration range")
        yield layer + ".scalars", entry, url, size


def fetch(root, cap, *, extra=False):
    total = EXTRA_TOTAL if extra else TOTAL
    if type(cap) is not int or cap < total:
        raise ValueError(f"Need a sample budget of {total} bytes")
    budget = Budget(total)
    jobs = list(calibration_plan() if extra else plan())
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
    for directory, jobs in ((root, plan()), (extra, calibration_plan())):
        for name, entry, _, _ in jobs:
            if name.endswith(".scalars"):
                data = verify((directory/(name+".bin")).read_bytes(), entry)
                layers[int(name.split(".")[0])] = len(calibration(data)) // 3
    if set(layers) != set(range(1, 72)):
        raise ValueError("Missing routed layer")
    return dict(layers=len(layers), experts=sum(layers.values()), scalars=sum(layers.values())*6)


def samples(root):
    """Yield full-K rows from experts 0 and 127, keeping original outer factors."""
    content = {name: verify((root/(name+".bin")).read_bytes(), entry)
               for name, entry, _, _ in plan()}
    for layer in LAYERS:
        factors = calibration(content[f"{layer}.scalars"])
        for proj, parts in (("w13", (1, 3)), ("w2", (2,))):
            names = [f"{layer}.experts.{e}.w{part}" for e in EXPERTS for part in parts]
            p = Projection("modelopt_nvfp4", len(EXPERTS), ROWS*len(parts), WIDTH, 4 if proj == "w13" else 1)
            yield dict(layer=layer, name=proj, projection=p,
                       weight=b"".join(content[n+".weight"] for n in names),
                       scales=b"".join(content[n+".weight_scale"] for n in names),
                       globals=[factors[e, parts[0]][1] for e in EXPERTS],
                       input_scale=factors[0, parts[0]][0])


def bank(row, device="cpu"):
    import torch
    from .modelopt import Bank

    p = row["projection"]

    def tensor(key, shape):
        return torch.frombuffer(bytearray(row[key]), dtype=torch.uint8).view(shape).to(device)

    return Bank(tensor("weight", p.weight_shape), tensor("scales", p.scale_shape),
                torch.tensor(row["globals"], dtype=torch.float32, device=device),
                torch.tensor([row["input_scale"]], dtype=torch.float32, device=device))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--fetch-cap-bytes", type=int, help="Enable network reads up to the sample budget")
    parser.add_argument("--extra-calibration", type=Path, help="Also audit input and global scales in layers 2–70")
    parser.add_argument("--fetch-extra-cap-bytes", type=int, help="Enable bounded reads for the extra scalar audit")
    args = parser.parse_args()
    if args.fetch_extra_cap_bytes is not None and args.extra_calibration is None:
        parser.error("--fetch-extra-cap-bytes requires --extra-calibration")
    if args.fetch_cap_bytes is not None:
        fetch(args.directory, args.fetch_cap_bytes)
    for row in samples(args.directory):
        print(row["layer"], row["name"], row["projection"], row["input_scale"], row["globals"])
    if args.extra_calibration is not None:
        if args.fetch_extra_cap_bytes is not None:
            fetch(args.extra_calibration, args.fetch_extra_cap_bytes, extra=True)
        print(audit_calibration(args.directory, args.extra_calibration))
