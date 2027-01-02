"""Drawing traversal with a synthetic source and controlled responses."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from scripts import mini_traversal as tiles


class Page(tiles.Traversal):
    def __init__(self, width=1024, height=768):
        self.calls = self.tokens = 0
        self.cancelled = False
        self.doc = [SimpleNamespace(rect=SimpleNamespace(width=width, height=height))]

    def inspect_region(self, page, x1, y1, x2, y2, resolution):
        rect = self.page(page).rect
        scale, size, tokens = tiles.region.geometry(
            rect.width, rect.height, x1, y1, x2, y2, resolution, limit=self.render_limit
        )
        self._reserve(tokens)
        return tiles.region.View(
            b"fixture",
            dict(
                size=list(size),
                region=[x1, y1, x2, y2],
                visual_tokens=tokens,
                pixels_to_source=[1 / scale, 0, 0, 1 / scale, x1, y1],
            ),
        )


def label(x, y, **changes):
    return (
        dict(label="1", feature="A", value="12.50", unit="mm", tolerance="±0.05", x=x, y=y, ambiguous=False)
        | changes
    )


@pytest.mark.parametrize("side", [640, 1280, 1600])
def test_clipped_corner_and_deterministic_coverage(tmp_path, side):
    result = tiles.traverse(Page(), 1, 640, side, tmp_path / "first")
    assert result == tiles.traverse(Page(), 1, 640, side, tmp_path / "second")
    assert result == json.loads((tmp_path / "first/report.json").read_text())
    assert result["complete_coverage"] and result["groups"] is None
    assert [v["region"] for v in result["views"]] == [
        [0, 0, 640, 640],
        [512, 0, 1024, 640],
        [0, 512, 640, 768],
        [512, 512, 1024, 768],
    ]
    assert result["views"][-1]["size"] == [side * 4 // 5, side * 2 // 5]
    assert result["reserved_tokens"] == 192 + result["visual_tokens"]


@pytest.mark.parametrize("side, count, reason", [(640, 16, "tile limit"), (1600, 10, "token limit")])
def test_report_all_omissions(tmp_path, side, count, reason):
    report = tiles.traverse(Page(5248, 5248), 1, 640, side, tmp_path / "page")
    assert len(report["views"]) == count
    assert not report["complete_coverage"] and len(report["skipped"]) == 100 - count
    assert report["skipped"][0]["reason"] == reason
    assert report["reserved_tokens"] <= tiles.MAX_TOKENS


@pytest.mark.parametrize(
    "span,side,bounds",
    [
        (40, 640, None),
        (640, 1280, None),
        (True, 640, None),
        (640, 640, [0, 0, 1025, 768]),
        (640, 640, [0, 0, 1, float("nan")]),
    ],
)
def test_reject_before_request(tmp_path, span, side, bounds):
    with pytest.raises(ValueError):
        tiles.traverse(Page(), 1, span, side, tmp_path / "bad", bounds=bounds, ask=lambda *_: pytest.fail())
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize(
    "change", [{}, {"value": "12.5"}, {"unit": "cm"}, {"feature": "B"}, {"ambiguous": True}]
)
def test_boundary_and_distinct_repeated_label(tmp_path, change):
    replies = iter([[label(550, 250), label(50, 90)], [label(39, 250, **change)]])
    result = tiles.traverse(
        Page(),
        1,
        640,
        640,
        tmp_path / "page",
        bounds=[0, 0, 1024, 500],
        ask=lambda *_: json.dumps(next(replies)),
    )
    first, second = result["groups"]
    assert [r["point"] for r in first["observations"]] == [[550, 250], [551, 250]]
    assert first["review"] is bool(change)
    assert (first["answer"] is None) is bool(change)
    assert second["answer"]["value"] == "12.50"
    assert len(result["latency_ns"]) == 2
    assert tiles.score_groups(result["groups"], {}, lambda _, s: json.loads(s)) == dict(
        duplicates=["1"], counts={"1": None}
    )


def test_crossing_leaders_with_multiple_matches(tmp_path):
    replies = iter([[label(550, 60), label(552, 60)], [label(39, 60)]])
    result = tiles.traverse(
        Page(),
        1,
        640,
        640,
        tmp_path / "page",
        bounds=[0, 0, 1024, 500],
        ask=lambda *_: json.dumps(next(replies)),
    )
    assert len(result["groups"]) == 3
    assert all(g["review"] and g["answer"] is None for g in result["groups"])


@pytest.mark.parametrize(
    "bad", ['[{"x":0,"x":1}]', "{}", json.dumps([label(640, 0)]), json.dumps([label(0, 0), label(False, 0)])]
)
def test_malformed_tile_retains_raw_reply_without_partial_credit(tmp_path, bad):
    result = tiles.traverse(Page(), 1, 1024, 640, tmp_path / "page", ask=lambda *_: bad)
    assert result["groups"] == [] and result["invalid_replies"] == 1
    assert (tmp_path / "page/crop-000.txt").read_text() == bad


def test_cancellation(tmp_path):
    doc = Page()

    def abort(*_):
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        tiles.traverse(doc, 1, 640, 640, tmp_path / "page", ask=abort)
    assert doc.cancelled and doc.calls == 2
