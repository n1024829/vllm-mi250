"""Offline cache estimates and isolation checks, independent of Triton."""
import ast

import pytest

from scripts import mini_kv_probe as probe


def test_full_attention_payload():
    result = probe.geometry(262144)
    assert result["visits"] == [(5, 0), (11, 0), (17, 0), (11, 1), (17, 1),
                                (11, 2), (17, 2), (23, 0)]
    assert result["bf16_bytes"] == 8 * 2**30
    assert result["int8_bytes"] == 4 * 2**30
    assert result["fp32_scale_bytes"] == 128 * 2**20
    for bad in (0, -1, True, 0.5):
        with pytest.raises(ValueError):
            probe.geometry(bad)


def test_separate_reader_and_unchanged_control():
    module = probe.MINI_PARITY / "ops/attention.py"
    control = ast.parse(module.read_text(encoding="utf8"))
    original = next(f for f in control.body if isinstance(f, ast.FunctionDef)
                    and f.name == "_rel_attention_kernel")
    generated = {f.name: f for f in ast.parse(probe.source()).body if isinstance(f, ast.FunctionDef)}
    assert ast.dump(generated[original.name]) == ast.dump(original)
    reader = generated["_int8_attention"]
    assert [arg.arg for arg in reader.args.args[:5]] == ["Q", "K", "V", "KScale", "VScale"]
    assert not probe.params(64, 4)["DRAFT"] and probe.params(64, 4)["WINDOW"] == -1


def test_changed_control_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr(probe, "MINI_PARITY", tmp_path)
    (tmp_path / "ops").mkdir()
    (tmp_path / "ops/attention.py").write_text("# changed\n", encoding="utf8")
    with pytest.raises(ValueError, match="changed parity attention"):
        probe.source()
