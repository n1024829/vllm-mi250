"""Shared opt-in Nano MXFP4 arithmetic selector contracts."""

import os
import subprocess
import sys

import pytest

from vllm_cdna2.models.mistral5_nano import arithmetic


@pytest.fixture(autouse=True)
def clear_flags(monkeypatch):
    for name in arithmetic.FLAGS.values():
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize(
    "values,expected",
    [
        ({}, None),
        ({"fp16": "0", "int8": "0"}, None),
        ({"fp16": "1", "int8": "0"}, "fp16"),
        ({"fp16": "0", "int8": "1"}, "int8"),
    ],
)
def test_selects_at_most_one_mode(monkeypatch, values, expected):
    for mode, value in values.items():
        monkeypatch.setenv(arithmetic.FLAGS[mode], value)
    assert arithmetic.selected() == expected


def test_rejects_invalid_and_conflicting_flags(monkeypatch):
    for bad in ("", "true", "2", " 1"):
        monkeypatch.setenv(arithmetic.FLAGS["fp16"], bad)
        with pytest.raises(ValueError, match=arithmetic.FLAGS["fp16"]):
            arithmetic.selected()
        monkeypatch.delenv(arithmetic.FLAGS["fp16"])
    monkeypatch.setenv(arithmetic.FLAGS["int8"], "yes")
    with pytest.raises(ValueError, match=arithmetic.FLAGS["int8"]):
        arithmetic.selected()
    monkeypatch.setenv(arithmetic.FLAGS["int8"], "1")
    monkeypatch.setenv(arithmetic.FLAGS["fp16"], "1")
    with pytest.raises(ValueError, match="exclusive"):
        arithmetic.selected()


def test_disabled_wrapper_is_identity():
    base = object()
    assert arithmetic.wrap_projector(base) is base
    assert arithmetic.wrap_projector(base, dispatch={}) is base


def test_unimplemented_mode_fails_closed(monkeypatch):
    monkeypatch.setenv(arithmetic.FLAGS["int8"], "1")
    with pytest.raises(ValueError, match="not implemented"):
        arithmetic.wrap_projector(object())


def test_selector_imports_nothing_heavy():
    code = (
        "import sys\n"
        "from vllm_cdna2.models.mistral5_nano import arithmetic\n"
        "assert arithmetic.selected() is None\n"
        "assert not {'torch', 'triton', 'vllm'}.intersection(sys.modules)\n"
    )
    env = {**os.environ}
    for name in arithmetic.FLAGS.values():
        env.pop(name, None)
    subprocess.run([sys.executable, "-c", code], env=env, check=True)
