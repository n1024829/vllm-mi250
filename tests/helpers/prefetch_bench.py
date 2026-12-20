







import random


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
