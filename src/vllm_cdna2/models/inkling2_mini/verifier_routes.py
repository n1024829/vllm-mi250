"""Opt-in, untimed TP1 Mini routing receipts. No token or expert IDs are saved."""

from collections import Counter
from contextlib import ExitStack

from vllm_cdna2.catalog import MINI, models
from vllm_cdna2.io import digest, read, rows
from vllm_cdna2.kernels.common.reference.numerics import visits
from vllm_cdna2.models.inkling2_mini.dspark_observe import MARKER, SCHEDULE, WORKER, _write
from vllm_cdna2.models.inkling2_mini.verifier import PATTERNS, capture_routes, histogram, routes

FILE = "verifier-routes.jsonl"
FLAG = "capture-routes.json"


def geometry(row, width, padded, prefill, eligible):
    slots = row["slots"]
    if (
        not row["phase"].startswith("measured-")
        or prefill
        or not eligible
        or any(s["incoming"] != 7 or s["width"] != 8 for s in slots)
    ):
        return None
    if width != len(slots) * 8 or width not in (8, 16) or padded not in (8, 16) or padded < width:
        raise ValueError("Unknown target verifier geometry")
    return {**{k: row[k] for k in ("seq", "phase", "start_sha256")}, "width": width, "padded": padded}


class RouteRecorder:
    """Installed at draft load, before FULL capture. Drain only on real worker returns."""

    def __init__(self, layers, directory, *, output=None):
        import torch

        marker = read(directory / MARKER)
        if (
            marker["version"] != 3
            or marker["smoke"]
            or read(directory / FLAG) != {"start_sha256": digest(marker["start_id"])}
        ):
            raise ValueError("Capture requires a dedicated native engine")
        self.path = (directory if output is None else output) / FILE
        self.buffer = torch.full((48, 16, 8), -1, device=layers[0].mlp.gate.weight.device, dtype=torch.int32)
        self.stack = ExitStack()
        self.collect = self.stack.enter_context(capture_routes(layers, self.buffer, both=True))

    def record(self, row, batch):
        info = geometry(
            row,
            int(batch.num_tokens),
            int(batch.num_tokens_after_padding),
            batch.has_prefill,
            batch.decode_graph_eligible,
        )
        if info:
            mask = [i < info["width"] for i in range(info["padded"])]
            counts = [s["experts_by_rows"] for s in self.collect(mask)]
            _write(self.path, dict(**info, counts=counts))
        # Between calls on the worker stream. A missing copy on the next
        # replay now fails histogram validation instead of reusing old IDs.
        self.buffer.fill_(-1)


def check_counts(counts, width):
    if (
        len(counts) != 16
        or any(type(n) is not int or n < 0 for n in counts)
        or sum(counts) > 128
        or any(counts[width:])
        or sum(i * n for i, n in enumerate(counts, 1)) != width * 8
    ):
        raise ValueError("Invalid verifier histogram")


def analyse(out, start):
    """Run after the native proof. Drop entire partially retired calls."""
    if read(out / FLAG) != {"start_sha256": digest(start)}:
        raise ValueError("Wrong capture engine")
    schedule = iter(e for e in rows(out / SCHEDULE) if e["returned"])
    records = iter(rows(out / FILE))
    order = visits(models()[MINI]["config"]["text_config"])
    formats = read(out / "worker-0.json")["formats"]
    if formats != ["nvfp4"] * 20 + ["mxfp8"] * 4:
        raise ValueError("Unexpected Mini expert formats")
    by_visit, grouped, calls, excluded = {}, {}, Counter(), Counter()
    references = {w: {p: histogram(routes(w, p))["experts_by_rows"] for p in PATTERNS} for w in (8, 16)}
    for call, worker in zip(rows(out / "draft-calls.jsonl"), rows(out / WORKER), strict=True):
        if worker["phase"] == "startup":
            continue
        returned = next(schedule, None)
        if (
            not returned
            or returned["phase"] != worker["phase"]
            or worker["seq"] != call["seq"]
            or worker["start_sha256"] != digest(start)
            or [s["owner_sha256"] for s in returned["slots"]] != [s["owner_sha256"] for s in worker["slots"]]
        ):
            raise ValueError("Unmatched scheduler return")
        info = geometry(
            worker, call["width"], call["padded"], call["has_prefill"], call["decode_graph_eligible"]
        )
        if not info:
            if worker["phase"].startswith("measured-"):
                excluded["prefill_or_partial"] += 1
            continue
        record = next(records, {})
        counts = record.pop("counts", [])
        if info != record or len(counts) != len(order):
            raise ValueError("Missing, stale or reordered verifier capture")
        width = info["width"]
        for hist in counts:
            check_counts(hist, width)
        if any(s["retired"] for s in returned["slots"]):
            excluded["retired"] += 1
            continue
        if info["padded"] != width or worker["execution"] is None:
            excluded["padded_or_terminal"] += 1
            continue
        calls[str(width)] += 1
        for visit, ((layer, step), hist) in enumerate(zip(order, counts, strict=True)):
            fmt = formats[layer]
            key = f"{width}/{fmt}"
            a = by_visit.setdefault(
                f"{width}/{visit}", dict(layer=layer, loop_pass=step, format=fmt, experts_by_rows=[0] * 16)
            )
            b = grouped.setdefault(key, dict(experts_by_rows=[0] * 16, closest={p: 0 for p in PATTERNS}))
            for target in (a, b):
                for i, n in enumerate(hist):
                    target["experts_by_rows"][i] += n

            # L1 distance on assignment counts. This is a proxy for the
            # synthetic workload mix, never a measurement of kernel speed.
            def distance(p):
                return sum((i + 1) * abs(n - references[width][p][i]) for i, n in enumerate(hist))

            b["closest"][min(PATTERNS, key=distance)] += 1
    if next(schedule, None) is not None or next(records, None) is not None or not calls:
        raise ValueError("Incomplete route evidence or orphan record")
    return dict(calls=dict(calls), excluded=dict(excluded), by_visit=by_visit, grouped=grouped)
