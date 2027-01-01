"""Run pre-rendered 640-pixel drawing fixtures on an isolated Mini image server."""

import argparse
import base64
import json
import math
import struct
import time
from collections import Counter, defaultdict
from pathlib import Path

from scripts import mini_drawings as drawings
from vllm_cdna2 import serve, telemetry

HELD_OUT_SHA256 = "7e34fe8c6cf1cf2ccf02dad6c9cc5fc384737b9f802c4b0657680d64e1c5b0a1"


def inventory(root):
    data = (root / "manifest.json").read_bytes()
    if drawings.digest(data) != HELD_OUT_SHA256:
        raise ValueError("Unregistered fixture manifest")
    cases = json.loads(data, object_pairs_hook=drawings.unique_object)
    expected = [
        f"{sheet[0]}-{source}-{view}-640"
        for sheet in drawings.SHEETS[1:]
        for source in ("vector", "scan")
        for view in drawings.REGIONS
    ]
    if [row["case"] for row in cases] != expected:
        raise ValueError("Expected the complete registered 640-pixel held-out inventory")
    for row in cases:
        png = (root / (row["case"] + ".png")).read_bytes()
        if drawings.digest(png) != row["png_sha256"] or png[:8] != b"\x89PNG\r\n\x1a\n":
            raise ValueError("Image mismatch")
        w, h = struct.unpack(">II", png[16:24])
        if [w, h] != row["size"] or max(w, h) != 640 or min(w, h) < 1:
            raise ValueError("Image dimensions")
        if math.ceil(w / 40) * math.ceil(h / 40) != row["visual_tokens"]:
            raise ValueError("Image budget")
        row["image"] = base64.b64encode(png).decode("ascii")
    return cases


def request(row):
    parts = [
        dict(type="image_url", image_url=dict(url="data:image/png;base64," + row["image"])),
        dict(type="text", text=row["question"]),
    ]
    return dict(
        model=serve.MODEL,
        messages=[dict(role="user", content=parts)],
        reasoning_effort="none",
        temperature=0,
        seed=456,
        return_token_ids=True,
        max_tokens=384,
    )


def grade(row, response):
    ids = response["prompt_token_ids"]
    n = row["visual_tokens"]
    if ids.count(200005) != 1 or ids.count(200054) != n or len(ids) != response["usage"]["prompt_tokens"]:
        raise ValueError("Image prompt accounting")
    start = ids.index(200005) + 1
    if ids[start : start + n] != [200054] * n:
        raise ValueError("Image positions")
    (choice,) = response["choices"]
    if choice["finish_reason"] != "stop" or choice["message"].get("tool_calls"):
        return Counter(total=len(row["answers"]), invalid=len(row["answers"]))
    return drawings.score(row["answers"], choice["message"]["content"])


def measure(cases, out):
    counts = defaultdict(Counter)
    with out.open("x") as stream:
        for row in cases:
            body = request(row)
            start = time.monotonic()
            response = serve.call("/v1/chat/completions", body, timeout=180)
            seconds = time.monotonic() - start
            devices = telemetry.snapshot()["hbm_devices"]
            record = dict(
                case=row["case"],
                png_sha256=row["png_sha256"],
                seconds=seconds,
                hbm_after_bytes=[item["used_bytes"] for item in devices],
                response=response,
            )
            print(json.dumps(record, allow_nan=False), file=stream, flush=True)
            _, source, view, _ = row["case"].split("-")
            counts[source + ("-page" if view == "page" else "-crops")].update(grade(row, response))
    return {group: drawings.summarize(count) for group, count in counts.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summary = measure(inventory(args.fixtures), args.output)
    print(json.dumps(summary, indent=2))
    if not all(report["pass"] for report in summary.values()):
        raise SystemExit("Some labels were incorrect or unanswered")
