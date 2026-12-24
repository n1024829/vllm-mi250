"""Smoke-test the wheel inside a new venv before installing extras."""

import importlib
import importlib.metadata
import importlib.util
import json
import pkgutil
import subprocess
import sys
from pathlib import Path

for name in ("torch", "triton", "vllm"):
    assert importlib.util.find_spec(name) is None, f"Use an empty virtual environment without {name}"
cli = importlib.import_module("vllm_cdna2.cli")
plugin = importlib.import_module("vllm_cdna2.plugin")

distribution = importlib.metadata.distribution("vllm-cdna2")
root = Path(distribution.locate_file("vllm_cdna2")).resolve()
assert root == Path(cli.__file__).resolve().parents[1], "Package shadowed by a different checkout"
commands = distribution.entry_points.select(group="console_scripts", name="vllm-cdna2")
(command,) = commands
assert command.load() is cli.main

# These control and qualification modules must load before optional dependencies
# are installed. Do not walk runtime workers that intentionally import PyTorch.
modules = {m.name for m in pkgutil.walk_packages(cli.__path__, "vllm_cdna2.cli.")}
modules.update(
    "vllm_cdna2." + m.name for m in pkgutil.iter_modules([str(root)]) if not m.name.startswith("_")
)
modules.update(
    "vllm_cdna2.models.mistral5_nano." + name
    for name in ("run_4k", "performance", "session", "qualification", "http_4k", "mini_4k", "mtp_replay")
)
for name in sorted(modules):
    module = importlib.import_module(name)
    assert Path(module.__file__).resolve().is_relative_to(root), name
for action in ("bench", "report", "compat", "doctor"):
    subprocess.run(
        [sys.executable, "-I", "-m", "vllm_cdna2", action, "--help"], check=True, stdout=subprocess.PIPE
    )
# --help bypasses the actual controller and cannot detect missing package data.
inventory = json.loads(subprocess.check_output([sys.executable, "-I", "-m", "vllm_cdna2", "doctor"]))
assert inventory["checkpoint_check"] == "none" and inventory["runtime"]["vllm_commit"]
plugins = importlib.metadata.entry_points(group="vllm.general_plugins")
assert [(p.name, p.value) for p in plugins] == [("vllm_cdna2", "vllm_cdna2.plugin:register")]
assert next(iter(plugins)).load() is plugin.register
assert not {"torch", "triton", "vllm"}.intersection(sys.modules)
