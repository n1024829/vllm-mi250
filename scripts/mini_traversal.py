"""Optional drawing traversal with bounded serial crops and local provenance."""

import argparse
import asyncio
import json
import math
import time
from pathlib import Path

from scripts import mini_region as region

MAX_TILES = 16
MAX_TOKENS = 16384
FIELDS = ("label", "feature", "value", "unit", "tolerance")
SIDES = (640, 1280, 1600)


class Traversal(region.Drawing):
    """Separate document budget. Never accept model-selected paths or grid sizes."""

    render_limit = max(SIDES)

    def _reserve(self, tokens):
        if self.cancelled:
            raise asyncio.CancelledError
        if self.calls >= MAX_TILES + 1 or self.tokens + tokens > MAX_TOKENS:
            raise ValueError("Traversal budget exhausted")
        self.calls += 1
        self.tokens += tokens


def grid(bounds, span):
    """Row-major 20% overlap in displayed source units, including clipped edges."""
    x0, y0, x1, y1 = bounds
    if (
        type(span) is not int
        or not 40 <= span <= 8192
        or not all(map(region.number, bounds))
        or x0 < 0
        or y0 < 0
        or x1 - x0 < 1
        or y1 - y0 < 1
    ):
        raise ValueError("Invalid traversal bounds")
    step = 0.8 * span

    def count(length):
        return 1 + max(0, math.ceil(round((length - span) / step, 10)))

    cols, rows = count(x1 - x0), count(y1 - y0)
    if cols * rows > 256:
        raise ValueError("Grid too large to enumerate")
    boxes = []
    for row in range(rows):
        for col in range(cols):
            x, y = x0 + col * step, y0 + row * step
            boxes.append([x, y, min(x + span, x1), min(y + span, y1)])
    return boxes


def observations(reply, info, tile):
    """Map label anchor points from tile pixels back to the displayed page."""
    if type(reply) is not str or len(reply) > 4096:
        raise ValueError("Unbounded tile reply")
    rows = json.loads(reply, object_pairs_hook=region.unique)
    if not isinstance(rows, list) or len(rows) > 16:
        raise ValueError("Expected up to sixteen callouts")
    a, b, c, d, e, f = info["pixels_to_source"]
    width, height = info["size"]
    for row in rows:
        if (
            not isinstance(row, dict)
            or set(row) != {*FIELDS, "x", "y", "ambiguous"}
            or any(type(row[k]) is not str or not 1 <= len(row[k].strip()) <= 64 for k in FIELDS)
            or type(row["ambiguous"]) is not bool
            or not region.number(row["x"])
            or not region.number(row["y"])
            or not 0 <= row["x"] < width
            or not 0 <= row["y"] < height
        ):
            raise ValueError("Invalid tile observation")
        x, y = row["x"], row["y"]
        point = [a * x + c * y + e, b * x + d * y + f]
        yield dict(
            tile=tile,
            point=point,
            answer={k: row[k].strip() for k in FIELDS},
            ambiguous=row["ambiguous"],
            pixels=[x, y],
        )


def reconcile(rows, views, radius):
    """Do not chain near neighbours across the page or merge within one crop."""
    if not region.number(radius) or not 0 < radius <= 64:
        raise ValueError("Invalid matching radius")
    groups = []
    for row in rows:
        x, y = row["point"]
        label = row["answer"]["label"]
        matches = []
        for group in groups:
            if group["label"] != label:
                continue

            def overlaps(previous):
                left, top, right, bottom = views[previous["tile"]]["region"]
                other = views[row["tile"]]["region"]
                u, v = previous["point"]
                return (
                    row["tile"] != previous["tile"]
                    and left <= x < right
                    and top <= y < bottom
                    and other[0] <= u < other[2]
                    and other[1] <= v < other[3]
                    and math.dist(row["point"], previous["point"]) <= radius
                )

            if all(overlaps(previous) for previous in group["observations"]):
                matches.append(group)
        if len(matches) == 1:
            group = matches[0]
            if row["answer"] != group["observations"][0]["answer"]:
                group["review"] = True
        else:
            for candidate in matches:
                candidate["review"] = True
            group = dict(label=label, observations=[], review=bool(matches))
            groups.append(group)
        group["review"] |= row["ambiguous"]
        group["observations"].append(row)
    for group in groups:
        group["answer"] = None if group["review"] else group["observations"][0]["answer"]
    return groups


def score_groups(groups, expected, score):
    """Adapt numbered #456 fixtures only. Repeated labels need human review."""
    result = {}
    duplicates = []
    for group in groups:
        label = group["label"]
        if label in result:
            duplicates.append(label)
            result[label] = None
        elif group["review"]:
            result[label] = None
        else:
            result[label] = {k: group["answer"][k] for k in FIELDS if k != "label"}
    return dict(duplicates=duplicates, counts=score(expected, json.dumps(result)))


def traverse(doc, page, span, side, out, *, ask=None, bounds=None):
    if type(side) is not int or side not in SIDES or (ask is not None and side > region.SIDE):
        raise ValueError("Larger tiles are offline renders only")
    if doc.calls or doc.tokens:
        raise ValueError("Start a fresh document for each traversal")
    rect = doc.page(page).rect
    area = [0, 0, rect.width, rect.height] if bounds is None else list(bounds)
    boxes = grid(area, span)
    if area[2] > rect.width or area[3] > rect.height:
        raise ValueError("Region outside page")
    out.mkdir()
    overview = doc.overview(page)
    (out / "overview.png").write_bytes(overview.png)
    report = dict(
        overview=overview.info, area=area, side=side, span=span, views=[], skipped=[], latency_ns=[]
    )
    rows = []
    for index, box in enumerate(boxes):
        # Do not magnify a clipped corner beyond the scale of a full tile.
        extent = max(box[2] - box[0], box[3] - box[1])
        resolution = max(40, min(side, math.ceil(round(side * extent / span, 8))))
        _, _, cost = region.geometry(rect.width, rect.height, *box, resolution, limit=doc.render_limit)
        if index >= MAX_TILES or doc.tokens + cost > MAX_TOKENS:
            report["skipped"].append(
                dict(region=box, reason="tile limit" if index >= MAX_TILES else "token limit")
            )
            continue
        view = doc.inspect_region(page, *box, resolution)
        name = f"crop-{index:03d}"
        (out / f"{name}.png").write_bytes(view.png)
        tile = len(report["views"])
        report["views"].append(dict(view.info, file=f"{name}.png"))
        if ask is not None:
            width, height = view.info["size"]
            prompt = (
                f"Read numbered callouts on this {width} by {height} crop. Return only a JSON array. "
                "Each entry has strings label, feature, value, unit, tolerance, numbers x and y for "
                "the label centre in pixels from top left and boolean ambiguous for uncertain or "
                "crossing leaders. Preserve signs and decimals. Use [] if none."
            )
            start = time.perf_counter_ns()
            try:
                reply = ask(view.png, prompt)
            except (asyncio.CancelledError, KeyboardInterrupt):
                doc.cancel()
                raise
            doc.page(page)
            report["latency_ns"].append(time.perf_counter_ns() - start)
            if type(reply) is not str or len(reply) > 4096:
                raise ValueError("Unbounded tile reply")
            (out / f"{name}.txt").write_text(reply, encoding="utf-8")
            try:
                parsed = list(observations(reply, view.info, tile))
            except (ValueError, RecursionError):
                report["views"][-1]["invalid"] = True
            else:
                rows.extend(parsed)
    report["complete_coverage"] = not report["skipped"]
    report["visual_tokens"] = sum(view["visual_tokens"] for view in report["views"])
    report["reserved_tokens"] = doc.tokens
    report["invalid_replies"] = sum(bool(view.get("invalid")) for view in report["views"])
    report["groups"] = reconcile(rows, report["views"], span * 4 / side) if ask is not None else None
    (out / "report.json").write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--page", type=int, default=1)
    parser.add_argument("--span", type=int, required=True)
    parser.add_argument("--side", type=int, choices=SIDES, default=1280)
    parser.add_argument("--bounds", type=float, nargs=4)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    with args.source.open("rb") as stream:
        drawing = Traversal(stream.read(region.MAX_BYTES + 1))
    try:
        traverse(
            drawing,
            args.page,
            args.span,
            args.side,
            args.output,
            bounds=args.bounds,
            ask=region.chat if args.live else None,
        )
    finally:
        drawing.close()
