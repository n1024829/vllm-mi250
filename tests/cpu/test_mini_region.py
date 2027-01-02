"""Pure CPU tests for the client. No PDF libraries or serving stack required."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from scripts import mini_region as region

FIXED = dict(page=1, x1=32, y1=432, x2=672, y2=752, resolution=640)


@pytest.mark.parametrize(
    "bounds",
    [
        (-1, 0, 100, 100, 640),
        (1, 1, 1, 100, 640),
        (2, 2, 1, 1, 640),
        (0, 0, 0.25, 1, 640),
        (0, 0, 1025, 20, 640),
        (0, 0, 100, 769, 640),
        (0, 0, 100, 100, 641),
        (0, 0, 100, 100, False),
        (0, 0, float("nan"), 1, 640),
        (0, 0, 1, float("inf"), 640),
        (False, 0, 100, 100, 640),
        ("0", 0, 100, 100, 640),
    ],
)
def test_bad_bounds(bounds):
    with pytest.raises(ValueError):
        region.geometry(1024, 768, *bounds)


def test_aspect_and_patch_edges():
    assert region.geometry(1024, 768, 0, 0, 1024, 768, 640) == (0.625, (640, 480), 192)
    assert region.geometry(768, 1024, 0, 0, 768, 1024, 640) == (0.625, (480, 640), 192)
    assert region.geometry(1024, 768, 984, 687, 1024, 768, 81) == (1, (40, 81), 3)
    assert region.geometry(1024, 768, 983, 687, 1024, 768, 81) == (1, (41, 81), 6)


class MockDrawing(region.Drawing):
    def __init__(self):
        self.calls = self.tokens = 0
        self.cancelled = False
        self.doc = [SimpleNamespace(rect=SimpleNamespace(width=1024, height=768))]

    def inspect_region(self, page, x1, y1, x2, y2, resolution):
        self.page(page)
        _, _, n = region.geometry(1024, 768, x1, y1, x2, y2, resolution)
        self._reserve(n)
        return region.View(b"pixels", {"visual_tokens": n, "source_size": [1024, 768]})


@pytest.fixture()
def drawing(monkeypatch):
    monkeypatch.setattr(region, "marked", lambda *args: b"outline")
    return MockDrawing()


def test_calls_and_cumulative_budget(drawing):
    for _ in range(3):
        drawing.inspect_region(1, 0, 0, 640, 640, 640)
    with pytest.raises(ValueError, match="budget"):
        drawing.inspect_region(1, 0, 0, 1, 1, 40)
    other = MockDrawing()
    for _ in range(4):
        other.inspect_region(1, 0, 0, 40, 40, 40)
    with pytest.raises(ValueError, match="budget"):
        other.inspect_region(1, 0, 0, 40, 40, 40)


@pytest.mark.parametrize(
    "reply",
    [
        dict(FIXED, path="private.pdf"),
        dict(FIXED, page=2),
        dict(FIXED, page=True),
        dict(FIXED, x2=2048),
        dict(FIXED, resolution=1280),
        {},
        ["read"],
    ],
)
def test_reject_untrusted_tool_call(drawing, tmp_path, reply):
    outputs = iter(["x", "y", json.dumps(reply)])
    with pytest.raises(ValueError):
        region.compare(drawing, 1, "Read label", FIXED, lambda *_: next(outputs), tmp_path / "case")
    assert not (tmp_path / "case/chosen.png").exists()


@pytest.mark.parametrize("crop", [None, FIXED])
def test_chosen_or_abstained(drawing, tmp_path, crop):
    outputs = iter(["?", "A", json.dumps(crop), "A"])
    result = region.compare(drawing, 1, "Read label", FIXED, lambda *_: next(outputs), tmp_path / "case")
    assert result == dict(overview="?", fixed="A", chosen="A" if crop else None)
    assert drawing.tokens == 192 * 2 + 128 * (2 if crop else 1)
    assert drawing.calls == (4 if crop else 3)


def test_cancel_before_next_query(drawing, tmp_path):
    sent = []

    def interrupt(png, prompt):
        sent.append(prompt)
        drawing.cancel()
        return "ignored"

    with pytest.raises(asyncio.CancelledError):
        region.compare(drawing, 1, "Read label", FIXED, interrupt, tmp_path / "case")
    assert sent == ["Read label"]
    with pytest.raises(asyncio.CancelledError):
        drawing.overview(1)


def test_duplicate_field():
    with pytest.raises(ValueError, match="Duplicate"):
        json.loads('{"x1":2,"x1":3}', object_pairs_hook=region.unique)
