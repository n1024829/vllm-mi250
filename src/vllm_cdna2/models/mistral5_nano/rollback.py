"""Audit accepted Nano target state against a previously clean serial trace.

A later sparse end position identifies the committed prefix of the preceding
window. Compare that prefix only, including the first state after a rollback.
"""

from hashlib import sha256

from vllm_cdna2.models.mistral5_nano.nano_full import require


def controls(directory, identity):
    from vllm_cdna2.io import read, sha
    from vllm_cdna2.models.mistral5_nano.nano_full import CASES

    result = read(directory / "result.json")
    require(
        result["stage"] == "complete"
        and result["arm"] == "target-1"
        and result["identity"] == identity
        and len(result["passes"]) == 2
        and result["passes"][0]["digest"] == result["passes"][1]["digest"]
        and "speculative_config" not in result["settings"],
        "Invalid serial control",
    )
    controls = {}
    for name in CASES:
        path = directory / f"states-{name}.json"
        require(sha(path) == result["traces"][name], "Changed control trace")
        controls[name] = read(path)
    return controls


def observer(records, prefill):
    import torch

    def fp(t):
        return sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()

    def observe(prefix, kind, streams, routes, cache, meta):
        if len(records) < 44:
            prefill(prefix, kind, streams, routes, cache, meta)
            return
        n = len(streams)
        require(1 <= n <= 4 and len(records) < 44 * 9, "Invalid verification window")
        row = dict(
            layer=int(prefix.split(".")[1]),
            residual=[fp(t) for t in streams],
            routes=routes.tolist() if routes is not None else [],
        )
        if kind == "M":
            if meta.spec_state_indices_tensor is not None:
                (slots,) = meta.spec_state_indices_tensor.tolist()
                (row["incoming"],) = meta.num_accepted_tokens.tolist()
                require(meta.spec_query_start_loc.tolist() == [0, n], "Split speculative window")
            else:
                slots = meta.non_spec_state_indices_tensor.tolist()
                require(n == len(slots) == 1, "Expected single decode")
            require(len(slots) >= n and all(0 < s < len(cache[0]) for s in slots[:n]), "Bad state slot")
            row["conv"] = [fp(cache[0][slots[0], j : j + 3]) for j in range(n)]
            row["memory"] = [fp(cache[1][s]) for s in slots[:n]]
        elif kind == "*":
            require(len(meta.slots) == n and bool((meta.slots >= 0).all()), "Invalid verification KV")
            row["ends"] = meta.ends.tolist()
            block, offset = meta.slots // cache.p, meta.slots % cache.p
            row["kv"] = [fp(t) for t in cache.kv[block, offset]]
            row["keys"] = [fp(t) for t in cache.keys[block, offset]]
            row["scales"] = [fp(t) for t in cache.scales[block, offset, None]]
        records.append(row)

    return observe


def verify(serial, actual, prompt, decisions, depth):
    from vllm_cdna2.models.mistral5_nano.layout import layers

    pattern = [i for i, _, _ in layers()]
    require(
        type(depth) is int and depth in (1, 2, 3) and [r["layer"] for r in serial] == pattern * decisions,
        "Expected serial control and depth one to three",
    )
    require(
        len(serial) == 44 * decisions
        and 44 < len(actual) <= len(serial) + 44
        and len(actual) % 44 == 0
        and actual[:44] == serial[:44],
        "Different target prefill or incomplete trace",
    )
    for row, (_, kind, moe) in zip(serial, list(layers()) * decisions, strict=True):
        required = ("conv", "memory") if kind == "M" else ("kv", "keys", "scales") if kind == "*" else ()
        require(
            row["residual"] and all(row.get(k) for k in required) and bool(row["routes"]) == moe,
            "Incomplete serial control",
        )
    frames = []
    for pos in range(44, len(actual), 44):
        rows = actual[pos : pos + 44]
        ends = [row["ends"] for row in rows if "ends" in row]
        require(len(ends) == 8 and all(x == ends[0] for x in ends), "Inconsistent verification history")
        width = len(ends[0])
        require(width, "Empty verification window")
        start = ends[0][0] - prompt
        require(
            1 <= width <= depth + 1
            and ends[0] == list(range(prompt + start, prompt + start + width))
            and (frames or start == 1)
            and start <= decisions,
            "Wrong absolute positions",
        )
        incoming = [r["incoming"] for r in rows if "incoming" in r]
        if incoming:
            used = start - frames[-1][0] if frames else 1
            require(incoming == [used] * 32, "Wrong recurrent rollback offset")
        require(width == 1 or incoming, "Unverified speculative offsets")
        # A pipelined worker can consume the last output after the request
        # reaches its limit. This frame contributes no scored decision.
        if start == decisions:
            require(
                frames
                and pos + 44 == len(actual)
                and 0 < start - frames[-1][0] <= frames[-1][1]
                and incoming
                and [row["layer"] for row in rows] == pattern
                and all(len(row["residual"]) == width for row in rows),
                "Invalid terminal lookahead",
            )
            break
        frames.append((start, width, rows))
    windows = []
    for i, (start, width, rows) in enumerate(frames):
        end = frames[i + 1][0] if i + 1 < len(frames) else decisions
        require(0 < end - start <= width, "Missing or repeated verification positions")
        for j in range(end - start):
            for layer, r in enumerate(rows):
                ref = serial[(start + j) * 44 + layer]
                require(r["layer"] == ref["layer"] and len(r["residual"]) == width, "Wrong block order")
                for key in ("conv", "memory", "kv", "keys", "scales", "residual", "routes"):
                    if key in ref and ref[key]:
                        value = [r[key][j]] if key in ("residual", "routes") else r[key][j]
                        require(value == ref[key], f"Rollback {key} at {start + j + 1}/{r['layer']}")
        windows.append(
            dict(
                width=width,
                committed=end - start,
                resumed_after_rejection=i + 1 < len(frames) and end - start < width,
            )
        )
    return windows


def graph_prefixes(frames, prompt, decisions, depth, *, fallback=False):
    """Validate every replay, optionally allowing a one-way depth-one fallback."""
    require(depth in (1, 2) and decisions > 1 and frames, "Invalid graph history")
    require(not fallback or depth == 1, "Only depth one supports fallback")
    width = depth + 1
    starts = []
    for frame in frames:
        ends = [r["ends"] for r in frame if "ends" in r]
        require(len(ends) == 8 and ends[0], "Missing graph KV history")
        previous_width = width
        if fallback and len(ends[0]) == 1:
            width = 1
        require(len(ends[0]) == width, "Invalid graph KV width")
        first = ends[0][0]
        require(ends == [list(range(first, first + width))] * 8, "Inconsistent graph KV history")
        start = first - prompt
        if starts:
            require(starts[-1] < decisions, "Repeated terminal lookahead")
            used = start - starts[-1]
        else:
            require(start == 1, "Missing first verification")
            used = 1
        incoming = [r["incoming"] for r in frame if "incoming" in r]
        require(1 <= used <= previous_width and incoming == [used] * 32, "Wrong graph rollback offset")
        starts.append(start)
    # A full window may advance beyond the last scored decision before the
    # host sees the stop. Never count the excess as accepted or compare it
    # against an unrelated row of the serial trace.
    require(starts[-1] + width >= decisions, "Incomplete scored history")
    return [
        (start, max(0, min(stop, decisions) - start))
        for start, stop in zip(starts, starts[1:] + [decisions], strict=True)
    ]
