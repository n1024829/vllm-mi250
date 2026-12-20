"""Standalone component benchmark. Default validation requires only the standard library."""

import argparse
import hashlib
import importlib.util
import json
import random
import statistics
import struct
import sys
from pathlib import Path


def text_hash(blob):
    # Ignore code object metadata, paths and build IDs. Hash executable bytes only.
    (offset,) = struct.unpack_from("<Q", blob, 40)
    stride, count, strings = struct.unpack_from("<HHH", blob, 58)

    def section(i):
        return struct.unpack_from("<I20xQQ", blob, offset + stride * i)

    _, names, _ = section(strings)
    for i in range(count):
        key, start, size = section(i)
        if blob[names + key : names + key + 6] == b".text\0" and 0 < size <= len(blob) - start:
            return hashlib.sha256(blob[start : start + size]).hexdigest()
    raise ValueError("Missing executable code")


def route(tokens):
    """Deterministic skew with unique IDs within each token. No saved traces needed."""
    rng = random.Random(1215 + tokens)
    lanes = [[] for _ in range(128)]
    for i in range(tokens):
        for j, e in enumerate(rng.sample(range(16), 4) + rng.sample(range(16, 128), 4)):
            lanes[e].append(i * 8 + j)
    slots, owners, widths = [], [], []
    r = tokens * 8
    for e, ids in enumerate(lanes):
        blocks = (len(ids) + 15) // 16
        slots.extend(ids + [r] * (blocks * 16 - len(ids)))
        owners.extend([e] * blocks)
        widths.extend(0 if i % 2 else min(2, blocks - i) for i in range(blocks))
    padded = len(slots)
    limit = min(128, r) + (r - min(128, r)) // 16
    if len(widths) > limit or sorted(i for i in slots if i != r) != list(range(r)):
        raise ValueError("Invalid route layout")
    pad = limit - len(widths)
    return slots + [r] * 16 * pad, owners + [-1] * pad, [padded], widths + [0] * pad


def plans(rows):
    """Prioritize the explicit pipeline and its ablations. Exclude spills and equal code."""
    jobs = []

    def add(kind, tokens, control, candidate, **kw):
        all_keys = control + candidate
        if any(rows[k]["spill"] for k in all_keys):
            return
        if [rows[k]["stats"]["text_sha256"] for k in control] == [
            rows[k]["stats"]["text_sha256"] for k in candidate
        ]:
            return
        jobs.append(dict(id=len(jobs), kind=kind, tokens=tokens, control=control, candidate=candidate, **kw))

    for t in (512, 256, 8, 16, 5, 10):
        tail = "_tail" if t % 2 else ""
        for fmt in ("nv", "mx"):
            loader = "int" if fmt == "nv" else "lut"

            def kernels(tag):
                keys = [fmt + p + "_" + tag + tail for p in ("13", "2")]
                return (["plan_" + str(128 + (8 * t - 128) // 16)] if tag.startswith("pair") else []) + keys

            variants = []
            if t >= 256:
                variants = ["pair_" + loader + "_" + v for v in ("next", "s1", "s2", "s3")]
                if fmt == "nv":
                    variants.extend(("pair_lut_s1", "pair_lut_next"))
            variants.extend("single_" + loader + "_" + v for v in ("next", "s1", "s2", "s3"))
            if fmt == "nv":
                variants.append("single_lut_next")
            for variant in variants:
                add("expert", t, kernels("single_lut_s1"), kernels(variant), fmt=fmt)
            # Isolate lookahead from pairing and decoding. For MX single tiles
            # the comparison above already uses the matching one-stage arm.
            if t >= 256:
                base = "pair_" + loader + "_"
                add("expert", t, kernels(base + "s1"), kernels(base + "next"), fmt=fmt)
            if fmt == "nv":
                add("expert", t, kernels("single_int_s1"), kernels("single_int_next"), fmt=fmt)
    for t in (512, 256, 8, 16, 1):
        for key in sorted(rows):
            if key.startswith(f"dense_{512 if t == 256 else t}_") and key.endswith("_s1"):
                seen = {rows[key]["stats"]["text_sha256"]}
                for stage in (2, 3):
                    other = key[:-1] + str(stage)
                    code = rows[other]["stats"]["text_sha256"]
                    if code not in seen:
                        add("dense", t, [key], [other])
                        seen.add(code)
    return jobs


def prepare(torch, job, rows, device):
    """Create reusable input buffers. Return grid and positional arguments for every launch."""
    t = job["tokens"]
    bf, fp = torch.bfloat16, torch.float32

    def normal(dims, dtype=bf):
        return torch.randn(dims, dtype=dtype, device=device)

    def alloc(dims, dtype):
        return torch.empty(dims, dtype=dtype, device=device)

    def integer(arr):
        return torch.tensor(arr, dtype=torch.int32, device=device)

    launches, outputs = {}, []
    keys = job["control"] + job["candidate"]
    if job["kind"] == "dense":
        cfg = rows[keys[0]]["constants"]
        streams = int(keys[0].split("_")[2])
        n, k, bm, bn = (cfg[x] for x in ("N", "K", "BM", "BN"))
        prefix = (streams,) if streams else ()
        groups = (k + 1023) // 1024 if cfg.get("SPLIT") else 1
        x = normal((*prefix, t, k))
        w = normal((*prefix, n, k))
        y = alloc((groups, *prefix, t, n), fp if rows[keys[0]]["signature"]["Y"] == "*fp32" else bf)
        mblocks, nblocks = (t + bm - 1) // bm, (n + bn - 1) // bn
        grid = (streams, mblocks, nblocks) if streams else (nblocks, mblocks, groups)
        for key in keys:
            launches[key] = (grid, (x, w, y, t))
        return launches, [y], None

    nv = job["fmt"] == "nv"
    slots, owners, end, expected = map(integer, route(t))
    widths = torch.empty_like(expected)
    for key in keys:
        if key.startswith("plan_"):
            launches[key] = ((1,), (owners, end, widths))
    for a, b in zip(job["control"][-2:], job["candidate"][-2:], strict=True):
        cfg = rows[a]["constants"]
        k, n = cfg["K"], cfg["N"]
        r = t * 8
        x = normal((r // cfg["REPEAT"], k), torch.float16 if nv else bf)
        # Finite byte ranges, no checkpoint or model runtime required.
        w = alloc((128, n, k // (2 if nv else 1)), torch.uint8)
        w.random_(0, 256 if nv else 127)
        s = alloc((128, n, k // (16 if nv else 32)), torch.uint8)
        s.random_(*((32, 64) if nv else (120, 128)))
        row = torch.ones(len(x), dtype=fp, device=device)
        peaks = torch.ones(128, dtype=fp, device=device)
        den = torch.ones(1, dtype=fp, device=device)
        y = alloc((r, n), bf)
        outputs.append(y)
        args = (x, w, s, row, peaks, den, slots, owners, end, y, r)
        for key in (a, b):
            launches[key] = ((len(owners), n // 32), ((widths,) if "_pair_" in key else ()) + args)
    return launches, outputs, (widths, expected) if len(job["candidate"]) == 3 else None


def execute(folder, job, rows, pairs):
    import torch
    import triton

    if (
        triton.__version__ != "3.9.0"
        or not torch.version.hip
        or torch.cuda.device_count() != 1
        or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx90a"
    ):
        raise RuntimeError("Requires Triton 3.9.0 and one visible gfx90a ROCm device")
    spec = importlib.util.spec_from_file_location("components", folder / "components.py")
    ns = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = ns
    spec.loader.exec_module(ns)
    torch.manual_seed(1215)
    launches, outputs, plan = prepare(torch, job, rows, "cuda")

    def launch(key):
        info = rows[key]
        grid, args = launches[key]
        cfg = {k: v for k, v in info["constants"].items() if k not in ("M", "T")}
        return getattr(ns, info["name"])[grid](*args, **cfg, **info["options"])

    def check(arm, reference=None):
        for y in outputs:
            y.fill_(float("nan"))
        if plan:
            plan[0].fill_(-1)
        for key in job[arm]:
            kernel = launch(key)
            if text_hash(kernel.asm["hsaco"]) != rows[key]["stats"]["text_sha256"]:
                raise ValueError("JIT machine code differs from offline screen for " + key)
        if plan and len(job[arm]) == 3 and not torch.equal(*plan):
            raise ValueError("Wrong tile pairing")
        for i, y in enumerate(outputs):
            if not y.isfinite().all() or (
                reference is not None and not torch.equal(y.view(torch.uint8), reference[i].view(torch.uint8))
            ):
                raise ValueError("Nonfinite or unequal component output")

    check("control")
    ref = [y.clone() for y in outputs]
    check("candidate", ref)
    arms = ("control", "candidate")
    for _ in range(5):
        for arm in arms:
            for key in job[arm]:
                launch(key)
    torch.cuda.synchronize()
    samples = {a: [] for a in arms}
    for i in range(pairs):
        for arm in arms if i % 2 == 0 else arms[::-1]:
            start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            start.record()
            for _ in range(10):
                for key in job[arm]:
                    launch(key)
            end.record()
            end.synchronize()
            samples[arm].append(start.elapsed_time(end) / 10)
    check("control", ref)
    check("candidate", ref)
    return dict(
        job=job,
        component_only=True,
        device=torch.cuda.get_device_name(0),
        torch=str(torch.__version__),
        triton=triton.__version__,
        samples_ms=samples,
        medians_ms={a: statistics.median(samples[a]) for a in arms},
        bitwise=True,
    )


def verify(folder):
    manifest = json.loads((folder / "plan.json").read_bytes())
    for name in ("components.py", "prefetch_bench.py", "summary.json", "LICENSE-2.0.txt", "NOTICE.txt"):
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != manifest["files"][name]:
            raise ValueError("Changed package member " + name)
    rows = json.loads((folder / "summary.json").read_bytes())["objects"]
    if plans(rows) != manifest["jobs"]:
        raise ValueError("Changed benchmark plan")
    return manifest["jobs"], rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--list", action="store_true")
    cli.add_argument("--execute", type=int, metavar="ID")
    cli.add_argument("--output", type=Path)
    cli.add_argument("--pairs", type=int, default=12)
    args = cli.parse_args()
    folder = Path(__file__).resolve().parent
    jobs, rows = verify(folder)
    if args.execute is None:
        print(json.dumps(jobs, indent=2) if args.list else f"Validated {len(jobs)} jobs. No device used.")
    else:
        if (
            args.list
            or args.output is None
            or args.output.exists()
            or not 0 <= args.execute < len(jobs)
            or args.pairs < 6
            or args.pairs % 2
        ):
            cli.error("Choose one ID, a fresh output path and an even pair count >=6")
        result = execute(folder, jobs[args.execute], rows, args.pairs)
        with args.output.open("x", encoding="utf8") as f:
            json.dump(result, f, indent=2)
