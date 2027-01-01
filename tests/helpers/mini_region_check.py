"""Reproduce the geometry checks using the generated #456 demo in a separate CPU environment."""

import json
import sys
import tempfile
from pathlib import Path

from scripts.mini_region import Drawing, compare


def verify(demo):
    import pymupdf as pdf

    for filename, factor in (("demo.pdf", 1), ("demo-scan.png", 2)):
        source = Drawing((demo / filename).read_bytes())
        try:
            details = source.details(1, "GENERAL")
            assert details["units"] == ("pt" if factor == 1 else "px")
            for name in ("words", "matches", "paths"):
                assert bool(details[name]) == (factor == 1)

            def crop(box, scale=factor):
                x1, y1, x2, y2 = (v * scale for v in box)
                return dict(page=1, x1=x1, y1=y1, x2=x2, y2=y2, resolution=640)

            selector = crop((35, 433, 671, 748))
            replies = iter(["unreadable", "+0.80 mm", json.dumps(selector), "+0.80 mm"])
            with tempfile.TemporaryDirectory() as root:
                output = Path(root) / "mock"
                result = compare(
                    source, 1, "Read offset C", crop((32, 432, 672, 752)), lambda *_: next(replies), output
                )
                assert result["chosen"] == result["fixed"] == "+0.80 mm"
                assert source.calls == 4 and source.tokens == 640
                assert (output / "chosen-marked.png").read_bytes() != (output / "overview.png").read_bytes()
                assert (output / "choose.png").read_bytes() == (output / "overview.png").read_bytes()
                meta = json.loads((output / "chosen.json").read_text())
                assert meta["region"] == [selector[k] for k in ("x1", "y1", "x2", "y2")]
        finally:
            source.close()

    for angle in (0, 90, 180, 270):
        with pdf.open(demo / "demo.pdf") as doc:
            doc[0].set_rotation(angle)
            source = Drawing(doc.tobytes())
        try:
            rect = source.page(1).rect
            view = source.inspect_region(1, rect.width - 101, rect.height - 191, rect.width, rect.height, 320)
            assert view.info["size"] == [170, 320] and view.info["rotation"] == angle
            forward = pdf.Matrix(*view.info["source_to_pixels"])
            back = pdf.Matrix(*view.info["pixels_to_source"])
            corner = pdf.Point(rect.width, rect.height)
            assert abs(corner * forward * back - corner) < 0.001
            (match,) = source.details(1, "GENERAL")["matches"]
            assert rect.contains(pdf.Rect(match))
            assert pdf.Rect(view.info["original_region"]) * source.page(1).rotation_matrix == pdf.Rect(
                view.info["region"]
            )
        finally:
            source.close()


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
    print("Mock selections, vector and scan sources, and rotated edge crops passed")
