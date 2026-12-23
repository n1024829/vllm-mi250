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
