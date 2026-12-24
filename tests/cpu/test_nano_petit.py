"""Scope and exact spelling of the two independent opt-ins."""

import pytest

from vllm_cdna2.models.mistral5_nano.layout import petit_tiles


def test_petit_opt_in(monkeypatch):
    w1, w2 = "VLLM_CDNA2_NANO_PETIT_W1", "VLLM_CDNA2_NANO_PETIT_W2"
    for name in (w1, w2):
        monkeypatch.delenv(name, raising=False)
    assert petit_tiles(candidate=True, draft=False) == (0, 0)
    for a in (0, 8, 16, 32):
        for b in (0, 8, 16, 32):
            monkeypatch.setenv(w1, str(a))
            monkeypatch.setenv(w2, str(b))
            assert petit_tiles(candidate=True, draft=False) == (a, b)
            assert petit_tiles(candidate=False, draft=True) == (0, 0)
            if a or b:
                with pytest.raises(ValueError, match="ordered Nano"):
                    petit_tiles(candidate=False, draft=False)
    for name in (w1, w2):
        for bad in ("", "1", "-8", "08", "64", "16 "):
            monkeypatch.setenv(name, bad)
            with pytest.raises(ValueError, match=name):
                petit_tiles(candidate=True, draft=False)
        monkeypatch.setenv(name, "0")


def test_single_widths(monkeypatch):
    from vllm_cdna2.models.mistral5_nano.layout import single_widths

    name = "VLLM_CDNA2_NANO_SINGLE"
    monkeypatch.delenv(name, raising=False)
    assert single_widths((32, 32)) is None
    for value in ("", "8", "16/4", "16/08", "8/8/8", "8/16 "):
        monkeypatch.setenv(name, value)
        with pytest.raises(ValueError):
            single_widths((32, 32))
    monkeypatch.setenv(name, "32/8")
    assert single_widths((32, 32)) == (32, 8)
    for tiles in ((0, 0), (32, 8), (16, 32)):
        with pytest.raises(ValueError):
            single_widths(tiles)
