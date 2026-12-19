"""Audit accepted Nano target state against a previously clean serial trace.

A later sparse end position identifies the committed prefix of the preceding
window. Compare that prefix only, including the first state after a rollback.
"""
from hashlib import sha256

from cdna2.io import read, sha


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def controls(path, checksum, report, cases):
    require(path and checksum and sha(path) == checksum, "Missing serial trace receipt")
    baseline = read(path)
    require(baseline["device_execution"] and baseline["status"] == "complete"
            and baseline["trace"] and not baseline["depth"] and not baseline.get("precise_bf16")
            and baseline["serial_projections"] and report["serial_projections"]
            and all(baseline[k] == report[k] for k in ("reference","plan","revision","prompts","files"))
            and len(baseline["passes"]) == 2, "Wrong rollback control")
    rows = {}
    for case in cases:
        item = path.parent/f"trace-{case}.json"
        require(sha(item) == baseline["traces"][case], "Changed serial trace")
        rows[case] = read(item)
    return rows


def observer(records, prefill):
    import torch

    def fp(t):
        return sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()

    def observe(prefix, kind, streams, routes, cache, meta):
        if len(records) < 44:
            prefill(prefix, kind, streams, routes, cache, meta)
            return
        n = len(streams)
        require(1 <= n <= 4 and len(records) < 44*8, "Invalid verification window")
        row = dict(layer=int(prefix.split(".")[1]), residual=[fp(t) for t in streams],
                   routes=routes.tolist() if routes is not None else [])
        if kind == "M":
            if meta.spec_state_indices_tensor is not None:
                slots, = meta.spec_state_indices_tensor.tolist()
                row["incoming"], = meta.num_accepted_tokens.tolist()
                require(meta.spec_query_start_loc.tolist() == [0,n], "Split speculative window")
            else:
                slots = meta.non_spec_state_indices_tensor.tolist()
                require(n == len(slots) == 1, "Expected single decode")
            require(len(slots) >= n and all(0 < s < len(cache[0]) for s in slots[:n]), "Bad state slot")
            row["conv"] = [fp(cache[0][slots[0],j:j+3]) for j in range(n)]
            row["memory"] = [fp(cache[1][s]) for s in slots[:n]]
        elif kind == "*":
            require(len(meta.slots) == n and bool((meta.slots >= 0).all()), "Invalid verification KV")
            row["ends"] = meta.ends.tolist()
            row["kv"] = [fp(t) for t in cache.kv[meta.slots//cache.p, meta.slots%cache.p]]
        records.append(row)
    return observe


def verify(serial, actual, prompt, decisions, depth):
    require(len(serial) == 44*decisions and 44 < len(actual) <= len(serial) and len(actual)%44 == 0
            and actual[:44] == serial[:44], "Different target prefill or incomplete trace")
    frames = []
    for pos in range(44,len(actual),44):
        rows = actual[pos:pos+44]
        ends = [row["ends"] for row in rows if "ends" in row]
        require(len(ends) == 8 and all(x == ends[0] for x in ends), "Inconsistent verification history")
        width = len(ends[0])
        start = ends[0][0]-prompt
        require(1 <= width <= depth+1 and ends[0] == list(range(prompt+start,prompt+start+width))
                and (frames or start == 1) and start < decisions, "Wrong absolute positions")
        incoming = [r["incoming"] for r in rows if "incoming" in r]
        if incoming:
            used = start-frames[-1][0] if frames else 1
            require(incoming == [used]*32, "Wrong recurrent rollback offset")
        require(width == 1 or incoming, "Unverified speculative offsets")
        frames.append((start,width,rows))
    windows = []
    for i,(start,width,rows) in enumerate(frames):
        end = frames[i+1][0] if i+1 < len(frames) else decisions
        require(0 < end-start <= width, "Missing or repeated verification positions")
        for j in range(end-start):
            for layer,r in enumerate(rows):
                ref = serial[(start+j)*44+layer]
                require(r["layer"] == ref["layer"] and len(r["residual"]) == width, "Wrong block order")
                for key in ("conv","memory","kv","residual","routes"):
                    if key in ref and ref[key]:
                        value = [r[key][j]] if key in ("residual","routes") else r[key][j]
                        require(value == ref[key], f"Rollback {key} at {start+j+1}/{r['layer']}")
        windows.append(dict(width=width, committed=end-start,
                            resumed_after_rejection=i+1<len(frames) and end-start < width))
    return windows
