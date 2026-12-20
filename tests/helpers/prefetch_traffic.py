"""Score causal route predictors and count logical weight tile traffic, without device data."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from cdna2.io import read, save, sha
from cdna2.models import MINI, ROOT, models
from cdna2.numerics import visits


def validate(data, target):
    meta = read(target)
    names = {v["name"] for v in read(ROOT / "configs/dspark-workloads.json") if not v.get("held_out")}
    schedule = visits(models()[MINI]["config"]["text_config"])
    cfg = data["config"]
    if (
        cfg["cpu_only"] is not True
        or cfg["schedule"] != [list(p) for p in schedule]
        or cfg["manifest"] != sha(target)
        or cfg["inputs"] != meta["config"]["inputs_sha256"]
        or set(data["cases"]) != names | {"chunk256", "chunk512"}
        or set(meta["cases"]) != names
    ):
        raise ValueError("Unpaired route set")
    values = {}
    for name, row in data["cases"].items():
        if name in names:
            info = meta["cases"][name]
            prompt, length = info["input_length"], info["tokens"] - 1
        else:
            prompt, length = int(name[5:]), 0
        ids = np.asarray(row["routes"])
        if (
            row["prompt"] != prompt
            or row["tokens"] != prompt + length
            or ids.shape != (48, prompt + length, 8)
            or ids.dtype.kind not in "iu"
            or ids.min() < 0
            or ids.max() >= 128
            or (np.diff(np.sort(ids, axis=2), axis=2) == 0).any()
        ):
            raise ValueError("Invalid route shape or expert IDs")
        values[name] = ids
    return values, sorted(names), schedule


def forecasts(arrays, names, schedule):
    # Use only development continuations. Fit each transition table without its evaluation prompt.
    masks = {}
    for name in names:
        ids = arrays[name]
        mask = np.zeros((*ids.shape[:2], 128), np.float32)
        np.put_along_axis(mask, ids, 1, axis=2)
        masks[name] = mask
    scores = {}

    def add(key, truth, pred):
        row = scores.setdefault(key, Counter(predictions=0, hits=0, needed=0))
        row.update(
            predictions=pred.size,
            hits=int(np.take_along_axis(truth, pred, axis=1).sum()),
            needed=int(truth.sum()),
        )

    def top(x):
        return np.argsort(-x, axis=-1, kind="stable")[..., :8]

    for v in range(1, len(schedule)):
        count = {k: masks[k][v].sum(0) for k in names}
        edges = {k: masks[k][v - 1].T @ masks[k][v] for k in names}
        total = sum(count.values())
        links = sum(edges.values())
        support = sum(masks[k][v - 1].sum(0) for k in names)
        layer, loop = schedule[v]
        for name in names:
            truth = masks[name][v]
            src = arrays[name][v - 1]
            train_rows = sum(arrays[k].shape[1] for k in names if k != name)
            freq = (total - count[name]) / train_rows
            # Shrink rare transitions toward unconditional selection, using 16 pseudo-observations.
            conditional = (links - edges[name] + 16 * freq) / (support - masks[name][v - 1].sum(0) + 16)[
                :, None
            ]
            signal = conditional[src].sum(1)
            predicted = top(signal)
            popular = np.broadcast_to(top(freq), src.shape)
            add("frequency", truth, popular)
            add("transition", truth, predicted)
            add("previous_layer_ids", truth, src)
            add("previous_token", truth[1:], arrays[name][v, :-1])
            if loop:
                prev = schedule.index((layer, loop - 1))
                add("earlier_pass", truth, arrays[name][prev])
                add("frequency_on_loop", truth, popular)
                add("transition_on_loop", truth, predicted)
                # Rank only previously routed IDs. No assumptions about topk ordering.
                prior = masks[name][prev]
                ranked = top(np.where(prior, signal, -1))
                for budget in (1, 2, 4, 8):
                    add(f"ranked_loop_{budget}", truth, ranked[:, :budget])
                    add(f"frequency_loop_{budget}", truth, popular[:, :budget])
                # Actual fetch unit is one expert per group, irrespective of how
                # many tokens selected it. Do not count duplicate forecasts as hits.
                for width in (5, 8, 10, 16):
                    end = len(truth) // width * width
                    if not end:
                        continue

                    def grouped(a):
                        return a[:end].reshape(-1, width, 128)

                    needed = grouped(truth).max(1)
                    candidates = grouped(prior).max(1)
                    score = grouped(signal).sum(1)
                    order = top(np.where(candidates, score, -1))
                    add(f"group_{width}_loop", needed, order)
                    add(f"group_{width}_transition", needed, top(score))
                    add(f"group_{width}_frequency", needed, popular[: len(needed)])
    return {
        k: dict(
            v,
            precision=v["hits"] / v["predictions"],
            coverage=v["hits"] / v["needed"],
            wasted=1 - v["hits"] / v["predictions"],
        )
        for k, v in scores.items()
    }


def traffic(ids, schedule):
    rows = []
    for v, (layer, loop) in enumerate(schedule):
        freq = np.bincount(ids[v].ravel(), minlength=128)
        single, paired = int(((freq + 15) // 16).sum()), int(((freq + 31) // 32).sum())
        active = int((freq > 0).sum())
        total = 2304 * (2304 + 1152)
        payload = total // 2 + total // 16 if layer < 20 else total + total // 32
        # A W2 K fragment spans all 72 output tiles. Scales are included.
        head = 2304 * (64 + (8 if layer < 20 else 2))
        rows.append(
            dict(
                visit=v,
                layer=layer,
                loop=loop,
                active=active,
                tiles=single,
                paired_tiles=paired,
                grouped_bytes=single * payload,
                paired_bytes=paired * payload,
                unique_bytes=active * payload,
                w2_first_fragment=active * head,
            )
        )
    sums = {
        k: sum(x[k] for x in rows)
        for k in (
            "tiles",
            "paired_tiles",
            "grouped_bytes",
            "paired_bytes",
            "unique_bytes",
            "w2_first_fragment",
        )
    }
    n = ids.shape[1]
    return dict(
        tokens=n,
        **sums,
        paired_fraction_saved=1 - sums["paired_bytes"] / sums["grouped_bytes"],
        fusion_a_intermediate_bytes=n * 8 * 1152 * 2 * 2 * len(rows),
        min_active=min(x["active"] for x in rows),
        max_active=max(x["active"] for x in rows),
        visits=rows,
    )


def analyse(data, target):
    values, names, schedule = validate(data, target)
    windows = {k: values[k][:, data["cases"][k]["prompt"] :] for k in names}
    widths = {}
    for m in (5, 8, 10, 16):
        chunks = [
            traffic(x[:, s : s + m], schedule)
            for x in windows.values()
            for s in range(0, x.shape[1] - m + 1, m)
        ]
        widths[str(m)] = dict(
            windows=len(chunks),
            **{
                k: sum(r[k] for r in chunks) / len(chunks)
                for k in ("grouped_bytes", "w2_first_fragment", "paired_bytes", "fusion_a_intermediate_bytes")
            },
        )
    return dict(
        cpu_only=True,
        logical_bytes=True,
        tokens=sum(x.shape[1] for x in windows.values()),
        forecasts=forecasts(windows, names, schedule),
        widths=widths,
        chunks={str(n): traffic(values["chunk" + str(n)], schedule) for n in (256, 512)},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("routes", "target", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Use a new report")
    report = analyse(read(args.routes), args.target / "trajectories.json")
    save(args.output, dict(report, routes_sha256=sha(args.routes)))
    print(report["forecasts"])
    print(report["widths"])
    print({k: v["paired_fraction_saved"] for k, v in report["chunks"].items()})
