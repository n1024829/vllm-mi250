"""Smoke-test the wheel inside a new venv before installing extras."""

import importlib
import importlib.metadata
import importlib.util
import pkgutil
import sys

for name in ("torch", "triton", "vllm"):
    assert importlib.util.find_spec(name) is None, f"Use an empty virtual environment without {name}"
cli = importlib.import_module("vllm_cdna2.cli")
importlib.import_module("vllm_cdna2.plugin")

for item in pkgutil.walk_packages(cli.__path__, "vllm_cdna2.cli."):
    importlib.import_module(item.name)
assert not {"torch", "triton", "vllm"}.intersection(sys.modules)
plugins = importlib.metadata.entry_points(group="vllm.general_plugins")
assert [(p.name, p.value) for p in plugins] == [("vllm_cdna2", "vllm_cdna2.plugin:register")]
