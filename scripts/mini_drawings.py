"""Generate and score synthetic Mini drawing fixtures offline. No server dependencies."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

SIDES = (640, 1280, 2048, 4096)
FONT_SHA = "690243adfefe0ce154b547db6205794bd30ac4277275179517a90994f4980648"
# Values are printed strings, including trailing zeros and explicit signs.
SHEETS = (
    ("demo", ("⌀12.50", "⌀1.25", "+0.80", "−0.08"), "±0.05"),
    ("h1", ("⌀16.40", "⌀1.64", "−0.70", "+0.07"), "±0.02"),
    ("h2", ("⌀2.35", "⌀23.50", "+0.09", "−0.90"), "±0.01"),
    ("h3", ("⌀3.08", "⌀30.80", "−0.06", "+0.60"), "±0.04"),
    ("h4", ("⌀41.20", "⌀4.12", "+0.30", "−0.03"), "±0.03"),
)
# Source page coordinates, origin at top left. Crops preserve the leader endpoints.
REGIONS = {
    "page": (0, 0, 1024, 768),
    "bores": (64, 80, 896, 432),
    "left": (32, 432, 672, 752),
    "right": (352, 432, 992, 752),
}
VISIBLE = {"page": "ABCD", "bores": "AB", "left": "C", "right": "D"}
FEATURES = ("A", "B", "C", "D")
FIELDS = ("feature", "value", "unit", "tolerance")
PROMPT = (
    "Read callouts {labels}. Follow each leader to its lettered feature. "
    "Use the general tolerance only where none is printed locally. "
    "Return only a JSON object keyed by callout number as a string. Each answer must have "
    "four string fields: feature, value, unit, tolerance. Preserve signs, diameter and ± symbols, "
    "all decimal places and trailing zeros. Use null for any unreadable callout. Do not guess."
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def key(sheet, view="page"):
    index = SHEETS.index(sheet)
    _, values, general = sheet
    result = {}
    for i, feature in enumerate(FEATURES):
        if feature not in VISIBLE[view]:
            continue
        # The crossing swaps endpoints. Label numbering varies independently.
        label = str(1 + (i + index) % 4)
        tolerance = ("±0.10", "±0.01", general, general)[i]
        result[label] = dict(feature=feature, value=values[i], unit="mm", tolerance=tolerance)
    return result


def unique_object(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("Duplicate response key")
    return result


def score(expected, response):
    """Count every expected label, including omissions. Reject duplicate or extra keys."""
    try:
        answers = json.loads(response, object_pairs_hook=unique_object)
    except (ValueError, TypeError):
        answers = None
    if not isinstance(answers, dict) or answers.keys() - expected.keys():
        return Counter(total=len(expected), invalid=len(expected))
    counts = Counter(total=len(expected))
    for label, truth in expected.items():
        if label not in answers:
            counts["omitted"] += 1
            continue
        answer = answers[label]
        if answer is None:
            counts["abstained"] += 1
            continue
        if (
            not isinstance(answer, dict)
            or answer.keys() != truth.keys()
            or not all(isinstance(v, str) and v.strip() for v in answer.values())
        ):
            counts["invalid"] += 1
            continue
        match = {f: answer[f].strip().replace("−", "-") == truth[f].replace("−", "-") for f in FIELDS}
        counts["value_and_unit"] += match["value"] and match["unit"]
        counts["tolerance"] += match["tolerance"]
        counts["feature"] += match["feature"]
        counts["exact" if all(match.values()) else "false_confident"] += 1
    return counts


def summarize(counts):
    """Descriptive Wilson intervals on label proportions, not independent page estimates."""
    n = counts["total"]
    if n <= 0:
        raise ValueError("No expected labels")
    report = {"total": n}
    for metric in (
        "exact",
        "value_and_unit",
        "tolerance",
        "feature",
        "false_confident",
        "abstained",
        "omitted",
        "invalid",
    ):
        k = counts[metric]
        p, z = k / n, 1.96
        denom = 1 + z**2 / n
        center = (p + z**2 / (2 * n)) / denom
        half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
        report[metric] = {
            "count": k,
            "fraction": p,
            "wilson95": [max(0, center - half), min(1, center + half)],
        }
    report["pass"] = counts["exact"] == n
    return report


def drawing(pdf, sheet, font):
    doc = pdf.open()
    page = doc.new_page(width=1024, height=768)
    page.insert_font(fontname="Drawing", fontbuffer=font)
    boxes = []

    def label(x, y, text, size, gray=0, rotate=0):
        page.insert_text((x, y), text, fontsize=size, fontname="Drawing", rotate=rotate, color=(gray,) * 3)

    def line(points, width=1.5, gray=0):
        page.draw_polyline(points, width=width, color=(gray,) * 3)

    page.draw_rect((12, 12, 1012, 756), width=2)
    label(44, 58, "INSPECTION PLATE    /    DIMENSIONS IN mm    /    NOT TO SCALE", 23)
    line([(12, 75), (1012, 75)])
    page.draw_rect((210, 260, 814, 645), width=2)
    index = SHEETS.index(sheet)
    crossed = index % 2 == 0
    by_feature = {answer["feature"]: (number, answer) for number, answer in key(sheet).items()}
    for i, feature in enumerate(FEATURES):
        number, answer = by_feature[feature]
        left = i % 2 == 0
        x = 340 if left else 684
        size = (24, 18, 15, 21)[(i + index) % 4]
        gray = (0, 0.35)[(i + index) % 2]
        width = (0.8, 1.6, 2.4)[(i + index) % 3]
        text = f"[{number}] {answer['value']} mm"
        if i < 2:
            text += " " + answer["tolerance"]
            page.draw_circle((x, 346), 56, width=2)
            label(x - 10, 357, feature, 30)
            start = 80 if left != crossed else 590
            target = (x, 290)
            line([(start, 158), (start + 160, 158), target], width, gray)
            label(start, 146, text, size, gray)
        else:
            page.draw_rect((x - 55, 498, x + 55, 590), width=2)
            label(x - 11, 555, feature, 30)
            target = (x - 55 if left else x + 55, 544)
            if left:
                line([(92, 566), (174, 566), target], width, gray)
                label(80, 650, text, size, gray, 90)
            else:
                line([(928, 508), (845, 508), target], width, gray)
                label(949, 450, text, size, gray, 270)
        page.draw_circle(target, 4, color=(0,) * 3, fill=(0,) * 3)
        boxes.append(
            dict(
                label=number,
                text=text,
                size_pt=size,
                stroke_pt=width,
                gray=gray,
                rotation=(0, 0, 90, 270)[i],
                target=target,
            )
        )
    line([(12, 674), (1012, 674)], 2)
    label(376, 724, "GENERAL TOL.  " + sheet[2] + " mm", 20)
    label(708, 726, "REV   " + str(index), 24)
    spans = [s for block in page.get_text("dict")["blocks"] for row in block["lines"] for s in row["spans"]]
    for box in boxes:
        (span,) = [s for s in spans if s["text"] == box["text"]]
        box["bbox"] = span["bbox"]
    return doc, boxes


def render(page, region, side):
    import pymupdf as pdf

    if side not in SIDES or region not in REGIONS:
        raise ValueError("Unregistered render")
    clip = pdf.Rect(REGIONS[region])
    scale = side / clip.width
    pix = page.get_pixmap(
        matrix=pdf.Matrix(scale, 0, 0, scale, -clip.x0 * scale, -clip.y0 * scale),
        clip=clip,
        colorspace=pdf.csGRAY,
    )
    if pix.width != side or pix.height != math.ceil(clip.height * scale):
        raise ValueError("Unexpected render size")
    return pix, scale


def generate(out, font, side, split):
    import pymupdf as pdf

    if pdf.VersionBind != "1.26.7" or digest(font) != FONT_SHA:
        raise ValueError("Pin PyMuPDF 1.26.7 and the registered DejaVu Sans font")
    if split not in ("demo", "held-out") or side not in SIDES:
        raise ValueError("Unregistered split or resolution")
    out.mkdir()
    manifest = []
    for sheet in SHEETS[:1] if split == "demo" else SHEETS[1:]:
        name = sheet[0]
        vector, boxes = drawing(pdf, sheet, font)
        original = vector.tobytes(no_new_id=True, deflate=True)
        (out / f"{name}.pdf").write_bytes(original)
        # One fixed 2048-pixel grayscale scan. Never regenerate it at the test size.
        scan, _ = render(vector[0], "page", 2048)
        raster = scan.tobytes("png")
        (out / f"{name}-scan.png").write_bytes(raster)
        scanned = pdf.open()
        scanned.new_page(width=1024, height=768).insert_image(scanned[0].rect, stream=raster)
        for source, doc, data in (("vector", vector, original), ("scan", scanned, raster)):
            for region in REGIONS:
                pix, scale = render(doc[0], region, side)
                png = pix.tobytes("png")
                case = f"{name}-{source}-{region}-{side}"
                (out / f"{case}.png").write_bytes(png)
                answers = key(sheet, region)
                labels = [
                    dict(b, cap_height_px=round((1493 / 2048) * b["size_pt"] * scale, 2))
                    for b in boxes
                    if b["label"] in answers
                ]
                manifest.append(
                    dict(
                        case=case,
                        source_sha256=digest(data),
                        png_sha256=digest(png),
                        region=REGIONS[region],
                        size=[pix.width, pix.height],
                        labels=labels,
                        visual_tokens=math.ceil(pix.width / 40) * math.ceil(pix.height / 40),
                        question=PROMPT.format(labels=", ".join(sorted(answers))),
                        answers=answers,
                    )
                )
        scanned.close()
        vector.close()
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--font", type=Path, required=True)
    parser.add_argument("--side", type=int, choices=SIDES, default=640)
    parser.add_argument("--split", choices=("demo", "held-out"), default="demo")
    args = parser.parse_args()
    generate(args.out, args.font.read_bytes(), args.side, args.split)
