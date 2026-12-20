"""Offline expert residency estimates and a separate, opt-in bounded range pack."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from urllib.parse import quote

from vllm_cdna2.catalog import DATA, model_shape, models
from vllm_cdna2.io import digest, read, save, sha
from vllm_cdna2.samples import MAX_SLICE, Budget, read_range, sample_plan

# A fixed upper bound prevents a bad lock or oversized budget from expanding the task.
MAX_PACK = 48 << 20


def _profiles():
    known = models()
    sizes = {(j["model"], j["file"]): j["bytes"] for j in sample_plan()["jobs"]}
    for source in read(DATA / "headers.lock.json")["sources"]:
        name, file = source["model"], source["file"]
        model = known[name]
        if source["revision"] != model["revision"]:
            raise ValueError("Sample revision differs from the model lock")
        yield model, source, sizes[name, file]


def _routed(name):
    return ".experts." in name or name.endswith(
        (".up_proj", ".down_proj", ".up_proj_scale", ".down_proj_scale", ".expert_output_norm.scale")
    )


def residency(*, gpus=1, hbm_gib=64, reserve_gib=8, bandwidth_gbs=24, hit_rate=0, host_gib=None):
    """Optimistic lower bounds. Decimal GB/s, binary GiB and a user-supplied hit rate."""
    values = [hbm_gib, reserve_gib, bandwidth_gbs, hit_rate]
    if host_gib is not None:
        values.append(host_gib)
    if (
        not all(math.isfinite(x) for x in values)
        or type(gpus) is not int
        or gpus not in (1, 2)
        or not 0 <= reserve_gib < hbm_gib
        or bandwidth_gbs <= 0
        or not 0 <= hit_rate <= 1
        or (host_gib is not None and host_gib <= 0)
    ):
        raise ValueError("Invalid device, memory, cache or bandwidth assumption")
    result = {}
    for model, src, _ in _profiles():
        shape = model_shape(model)
        cfg = model["config"].get("text_config", model["config"])
        fmt = src["format"]
        if shape["shared_intermediate"]:
            layers = cfg["num_hidden_layers"] - cfg["num_dense_blocks"]
        else:
            count = sum(g["tensors"] for g in model["quant_groups"] if g["compute"] == fmt)
            if not count or count % 2:
                raise ValueError("Expected paired expert tensors")
            layers = count // 2
        per_expert = 0
        for t in src["tensors"]:
            if _routed(t["tensor"]) and not t["tensor"].endswith("_denominator"):
                if t["shape"][0] != shape["experts"] or t["tensor_bytes"] % shape["experts"]:
                    raise ValueError("Nonuniform expert storage")
                per_expert += t["tensor_bytes"] // shape["experts"]
        item = result.setdefault(
            model["id"],
            {
                "packed_file_bytes": model["weight_bytes"],
                "formats": {},
                "all_routed_bytes": 0,
                "active_bytes_per_token": 0,
            },
        )
        item["formats"][fmt] = {"bytes_per_expert": per_expert, "layers": layers}
        item["all_routed_bytes"] += per_expert * layers * shape["experts"]
        item["active_bytes_per_token"] += per_expert * layers * shape["topk"]
    usable = int((hbm_gib - reserve_gib) * (1 << 30))
    for row in result.values():
        # Assume perfectly balanced shards and all non-routed weights resident.
        fixed = row["packed_file_bytes"] - row["all_routed_bytes"]
        if fixed < 0:
            raise ValueError("Expert storage exceeds the pinned checkpoint")
        room = max(0, usable * gpus - fixed)
        moved = math.ceil(row["active_bytes_per_token"] * (1 - hit_rate))
        floor = max(0, row["packed_file_bytes"] - usable * gpus)
        row.update(
            fixed_bytes_estimate=fixed,
            fixed_fits_balanced=fixed <= usable * gpus,
            full_fits_balanced=floor == 0,
            min_offloaded_bytes=floor,
            host_fits_offload_floor=None if host_gib is None else host_gib * (1 << 30) >= floor,
            routed_capacity_fraction=min(1, room / row["all_routed_bytes"]),
            transfer_bytes_per_token=moved,
            transfer_ms_per_token=moved / (bandwidth_gbs * 1e6),
        )
    if gpus == 8:
        from vllm_cdna2.layouts import SMALL, estimate

        result[SMALL]["tp8"] = estimate()
    return {
        "assumptions": {
            "devices": gpus,
            "hbm_gib_each": hbm_gib,
            "reserved_gib_each": reserve_gib,
            "host_gib": host_gib,
            "aggregate_GB_s": bandwidth_gbs,
            "assumed_hit_rate": hit_rate,
            "scope": "estimated balanced storage and transfer-only cost for one decode token",
        },
        "models": result,
    }


def range_plan():
    """64 rows from two experts straddling the EP split, with matched scales and routers."""
    plan = []
    for model, src, total in _profiles():
        experts = model_shape(model)["experts"]
        for t in src["tensors"]:
            name, shape, size = t["tensor"], t["shape"], t["tensor_bytes"]
            spans = []
            if _routed(name) and not name.endswith("_denominator"):
                if shape[0] != experts or size % experts:
                    raise ValueError("Bad expert stride")
                stride = size // experts
                if len(shape) == 3 and (shape[1] < 64 or stride % shape[1]):
                    raise ValueError("Bad projection stride")
                length = (stride // shape[1]) * 64 if len(shape) == 3 else stride
                spans.extend((e, e * stride, length) for e in (experts // 2 - 1, experts // 2))
            elif name.endswith(("shared_up_proj", "shared_down_proj")):
                spans.append((None, 0, size // shape[0] * 64))
            else:
                spans.append((None, 0, size))
            for expert, offset, length in spans:
                if not (0 < length <= size - offset and 0 < t["offset"] + size <= total):
                    raise ValueError("Range outside locked tensor")
                for delta in range(0, length, MAX_SLICE):
                    plan.append(
                        {
                            "model": model["id"],
                            "revision": model["revision"],
                            "file": src["file"],
                            "format": src["format"],
                            "tensor": name,
                            "expert": expert,
                            "total": total,
                            "offset": t["offset"] + offset + delta,
                            "length": min(MAX_SLICE, length - delta),
                        }
                    )
    count = sum(p["length"] for p in plan)
    if not 0 < count <= MAX_PACK:
        raise ValueError("Expanded pack outside the hard transfer limit")
    return {"schema_version": 1, "bytes": count, "ranges": plan}


def acquire(directory, cap, *, reader=read_range):
    plan = range_plan()
    if cap < plan["bytes"]:
        raise ValueError(f"Reserve {plan['bytes']} bytes before making any requests")
    directory.mkdir(parents=True, exist_ok=False)
    budget = Budget(plan["bytes"])
    receipt = {"plan_sha256": digest(plan), "reserved_bytes": plan["bytes"], "sha256": []}
    save(directory / "reservation.json", receipt)
    for item in plan["ranges"]:
        url = f"https://huggingface.co/{item['model']}/resolve/{item['revision']}/{quote(item['file'])}"
        start = item["offset"]
        data = reader(url, start, start + item["length"] - 1, item["total"], budget)
        if len(data) != item["length"]:
            raise ValueError("Incomplete expanded sample")
        checksum = hashlib.sha256(data).hexdigest()
        (directory / (checksum + ".bin")).write_bytes(data)
        receipt["sha256"].append(checksum)
    if budget.remaining:
        raise ValueError("Incorrect range accounting")
    save(directory / "ranges.json", receipt)
    return verify(directory, digest(receipt))


def verify(directory, expected):
    plan = range_plan()
    receipt = read(directory / "ranges.json")
    if (
        digest(receipt) != expected
        or receipt.get("plan_sha256") != digest(plan)
        or receipt.get("reserved_bytes") != plan["bytes"]
    ):
        raise ValueError("Expanded sample receipt mismatch")
    for item, checksum in zip(plan["ranges"], receipt["sha256"], strict=True):
        if len(checksum) != 64 or any(c not in "0123456789abcdef" for c in checksum):
            raise ValueError("Invalid range hash")
        path = directory / (checksum + ".bin")
        if path.is_symlink() or path.stat().st_size != item["length"] or sha(path) != checksum:
            raise ValueError("Changed sample payload")
    return {"bytes": plan["bytes"], "ranges": len(plan["ranges"]), "receipt_sha256": expected}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    costs = sub.add_parser("residency")
    costs.add_argument("--gpus", type=int, default=1)
    for flag, default in (
        ("hbm-gib", 64),
        ("reserve-gib", 8),
        ("bandwidth-gbs", 24),
        ("hit-rate", 0),
        ("host-gib", None),
    ):
        costs.add_argument("--" + flag, type=float, default=default)
    sub.add_parser("ranges")
    fetch = sub.add_parser("fetch")
    fetch.add_argument("directory", type=Path)
    fetch.add_argument("--cap-bytes", type=int, required=True)
    check = sub.add_parser("verify")
    check.add_argument("directory", type=Path)
    check.add_argument("--receipt-sha256", required=True)
    args = vars(cli.parse_args())
    action = args.pop("action")
    try:
        if action == "residency":
            data = residency(**args)
        elif action == "ranges":
            data = range_plan()
        elif action == "fetch":
            data = acquire(args["directory"], args["cap_bytes"])
        else:
            data = verify(args["directory"], args["receipt_sha256"])
        print(json.dumps(data, indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        sys.exit(f"Expert plan error: {exc}")


if __name__ == "__main__":
    main()
