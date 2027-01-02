"""Optional single-image drawing client. Only the operator selects the local source."""

import argparse
import asyncio
import base64
import hashlib
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path

SIDE = 640
MAX_BYTES = 16 * 1024**2
MAX_SOURCE_PIXELS = 16 * 1024**2
MAX_CALLS = 4
MAX_TOKENS = 768
FIELDS = ("page", "x1", "y1", "x2", "y2", "resolution")


@dataclass(frozen=True)
class View:
    png: bytes
    info: dict


def number(x):
    return type(x) in (float, int) and -1e6 <= x <= 1e6


def geometry(width, height, x1, y1, x2, y2, resolution, *, limit=SIDE):
    if (
        type(resolution) is not int
        or resolution < 40
        or resolution > limit
        or not all(map(number, (width, height, x1, y1, x2, y2)))
        or not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height)
        or min(x2 - x1, y2 - y1) < 1
    ):
        raise ValueError("Invalid source rectangle or resolution")
    scale = resolution / max(x2 - x1, y2 - y1)
    w, h = (math.ceil(round(length * scale, 8)) for length in (x2 - x1, y2 - y1))
    return scale, (w, h), math.ceil(w / 40) * math.ceil(h / 40)


class Drawing:
    render_limit = SIDE

    def __init__(self, data):
        if type(data) is not bytes or not 0 < len(data) <= MAX_BYTES:
            raise ValueError("Expected bounded document bytes")
        import pymupdf as pdf

        self.pdf = pdf
        self.sha256 = hashlib.sha256(data).hexdigest()
        self.calls = self.tokens = 0
        self.cancelled = False
        if data.startswith(b"%PDF-"):
            self.unit = "pt"
            self.doc = pdf.open(stream=data, filetype="pdf")
            if self.doc.needs_pass or not 1 <= len(self.doc) <= 16:
                self.doc.close()
                raise ValueError("Expected one to sixteen unencrypted pages")
        elif data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) >= 24 and data[12:16] == b"IHDR":
            w, h = struct.unpack(">II", data[16:24])
            if not (1 <= w <= 8192 and 1 <= h <= 8192 and w * h <= MAX_SOURCE_PIXELS):
                raise ValueError("Raster size exceeds budget")
            self.unit = "px"
            self.doc = pdf.open()
            page = self.doc.new_page(width=w, height=h)
            page.insert_image(page.rect, stream=data)
        else:
            raise ValueError("Use a trusted local PDF or PNG")

    def page(self, number):
        if self.cancelled:
            raise asyncio.CancelledError
        if type(number) is not int or not 1 <= number <= len(self.doc):
            raise ValueError("Invalid page")
        return self.doc[number - 1]

    def overview(self, page):
        rect = self.page(page).rect
        return self.inspect_region(page, 0, 0, rect.width, rect.height, SIDE)

    def _reserve(self, tokens):
        if self.cancelled:
            raise asyncio.CancelledError
        if self.calls >= MAX_CALLS or self.tokens + tokens > MAX_TOKENS:
            raise ValueError("Inspection budget exhausted")
        self.calls += 1
        self.tokens += tokens

    def inspect_region(self, page, x1, y1, x2, y2, resolution):
        p = self.page(page)
        rect = p.rect
        scale, size, tokens = geometry(
            rect.width, rect.height, x1, y1, x2, y2, resolution, limit=self.render_limit
        )
        self._reserve(tokens)
        clip = self.pdf.Rect(x1, y1, x2, y2)
        transform = self.pdf.Matrix(scale, 0, 0, scale, -x1 * scale, -y1 * scale)
        pix = p.get_pixmap(matrix=transform, clip=clip, alpha=False, annots=False)
        actual = (pix.width, pix.height)
        # MuPDF rounds very close fractional bounds to integer device coordinates.
        if max(actual) > resolution or min(actual) < 1 or any(abs(a - b) > 1 for a, b in zip(actual, size)):
            raise ValueError("Unexpected crop dimensions")
        actual_tokens = math.ceil(pix.width / 40) * math.ceil(pix.height / 40)
        if actual_tokens > tokens:
            raise ValueError("Unexpected visual tokens")
        png = pix.tobytes("png")
        meta = dict(
            source_sha256=self.sha256,
            page=page,
            rotation=p.rotation,
            units=self.unit,
            source_size=[rect.width, rect.height],
            region=list(clip),
            size=list(actual),
            original_region=list(clip * p.derotation_matrix),
            visual_tokens=actual_tokens,
            source_to_pixels=list(transform),
            pixels_to_source=list(~transform),
            png_sha256=hashlib.sha256(png).hexdigest(),
        )
        return View(png, meta)

    def details(self, page, search=""):
        """Local verification only. Return displayed coordinates and preserve source units."""
        if not isinstance(search, str) or len(search) > 128:
            raise ValueError("Invalid search text")
        p = self.page(page)

        def box(rect):
            return list(self.pdf.Rect(rect) * p.rotation_matrix)

        boxes = [dict(text=w[4], rect=box(w[:4])) for w in p.get_text("words")[:2048]]
        return dict(
            units=self.unit,
            rotation=p.rotation,
            words=boxes,
            matches=[box(r) for r in p.search_for(search)[:128]] if search else [],
            paths=[
                dict(bounds=box(path["rect"]), width=path.get("width"), type=path["type"])
                for path in p.get_drawings()[:2048]
            ],
        )

    def cancel(self):
        self.cancelled = True

    def close(self):
        self.cancel()
        self.doc.close()


def marked(overview, detail):
    """Draw verification outlines on a copy. Never alter either model input."""
    import pymupdf as pdf

    for field in ("source_sha256", "page", "rotation"):
        if overview.info[field] != detail.info[field]:
            raise ValueError("Region belongs to a different source page")
    with pdf.open() as doc:
        page = doc.new_page(width=overview.info["size"][0], height=overview.info["size"][1])
        page.insert_image(page.rect, stream=overview.png)
        rect = pdf.Rect(detail.info["region"]) * pdf.Matrix(*overview.info["source_to_pixels"])
        page.draw_rect(rect, color=(1, 0, 0), width=2)
        return page.get_pixmap().tobytes("png")


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate tool field")
    return result


def compare(doc, page, question, fixed, ask, out):
    """The endpoint receives a single PNG on each call, without paths or answers."""
    if not isinstance(question, str) or not 1 <= len(question.strip()) <= 1024:
        raise ValueError("Invalid question")
    if set(fixed) != set(FIELDS) or fixed["page"] != page:
        raise ValueError("Expected fixed crop on current page")
    out.mkdir()
    overview = doc.overview(page)
    control = doc.inspect_region(**fixed)

    def query(name, view, prompt):
        doc.page(page)
        (out / f"{name}.png").write_bytes(view.png)
        reply = ask(view.png, prompt)
        doc.page(page)
        if not isinstance(reply, str) or len(reply) > 4096:
            raise ValueError("Invalid model response")
        (out / f"{name}.json").write_text(json.dumps(dict(**view.info, prompt=prompt, reply=reply)))
        return reply

    try:
        results = {"overview": query("overview", overview, question)}
        results["fixed"] = query("fixed", control, question)
        (out / "fixed-marked.png").write_bytes(marked(overview, control))
        w, h = overview.info["source_size"]
        prompt = (
            f"Choose a detail for this question: {question}\n"
            f"Return only a JSON object with fields {', '.join(FIELDS)}. Use page {page}, "
            f"resolution {SIDE}, and coordinates in the displayed page from (0,0) top left to "
            f"({w},{h}) bottom right. Return null if ambiguous."
        )
        # Reusing the overview still spends another request and visual token budget.
        doc._reserve(overview.info["visual_tokens"])
        choice = json.loads(query("choose", overview, prompt), object_pairs_hook=unique)
        if choice is None:
            results["chosen"] = None
        else:
            if not isinstance(choice, dict) or set(choice) != set(FIELDS) or choice["page"] != page:
                raise ValueError("Out-of-scope region request")
            detail = doc.inspect_region(**choice)
            (out / "chosen-marked.png").write_bytes(marked(overview, detail))
            results["chosen"] = query("chosen", detail, question)
        return results
    except (asyncio.CancelledError, KeyboardInterrupt):
        doc.cancel()
        raise


def chat(png, prompt):
    from vllm_cdna2 import serve

    data = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
    content = [dict(type="image_url", image_url=dict(url=data)), dict(type="text", text=prompt)]
    result = serve.call(
        "/v1/chat/completions",
        dict(
            model=serve.MODEL,
            temperature=0,
            seed=461,
            reasoning_effort="none",
            max_tokens=192,
            messages=[dict(role="user", content=content)],
        ),
    )
    (choice,) = result["choices"]
    if choice["finish_reason"] != "stop" or choice["message"].get("tool_calls"):
        raise ValueError("Incomplete answer or unexpected tool call")
    return choice["message"]["content"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("question")
    parser.add_argument("--page", type=int, default=1)
    parser.add_argument("--fixed", type=float, nargs=4, required=True)
    args = parser.parse_args()
    with args.source.open("rb") as stream:
        doc = Drawing(stream.read(MAX_BYTES + 1))
    try:
        fixed = dict(zip(FIELDS, (args.page, *args.fixed, SIDE), strict=True))
        print(json.dumps(compare(doc, args.page, args.question, fixed, chat, args.output)))
    finally:
        doc.close()
