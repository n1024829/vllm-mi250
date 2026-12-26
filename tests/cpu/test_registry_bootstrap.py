"""Exercise the embedded child bootstrap without importing the real GPU runtime."""

import builtins
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import mock_open

import pytest

WORKER = Path(__file__).resolve().parents[2] / "scripts/mi210_tp2_probe.sh"
REGISTRY = "vllm.model_executor.models.registry"


def embedded_bootstrap():
    worker = WORKER.read_text()
    return worker.split("<<'REGISTRY_BOOTSTRAP'\n", 1)[1].split("\nREGISTRY_BOOTSTRAP\n", 1)[0]


def bootstrap(args, fail=False, tp2=False):
    block = embedded_bootstrap()
    imports = []

    def fake_import(name, *unused):
        if name == "os":
            return SimpleNamespace(environ={"CDNA2_TP2_BOOTSTRAP": "1"} if tp2 else {})
        if name == "re":
            return re
        if name == "sys":
            return SimpleNamespace(orig_argv=["python", *args])
        imports.append(name)
        if fail:
            raise ImportError(name)
        return SimpleNamespace()

    marker = mock_open()
    exec(block, {"__builtins__": {**vars(builtins), "__import__": fake_import, "open": marker}})
    if marker.called:
        marker().write.assert_called_once_with("torch-first\n")
        imports.append("marker")
    return imports


def test_order_is_scoped_to_registry_child():
    assert bootstrap(["-m", REGISTRY]) == ["torch"]
    for args in ([], ["-m", "pytest"], ["-c", "pass"], [REGISTRY], ["-m", REGISTRY, "extra"]):
        assert not bootstrap(args)
    with pytest.raises(SystemExit, match="Cold registry bootstrap failed"):
        bootstrap(["-m", REGISTRY], fail=True)


def test_tp2_spawn_only_and_fail_closed():
    command = "from multiprocessing.spawn import spawn_main; spawn_main(tracker_fd=5, pipe_handle=7)"
    args = ["-c", command, "--multiprocessing-fork"]
    assert not bootstrap(args)
    assert bootstrap(["-B", *args], tp2=True) == ["torch", "marker"]
    for other in (args[:-1], ["-c", "pass", args[-1]], ["-m", "pytest"], ["-c", command + "; x", args[-1]]):
        assert not bootstrap(other, tp2=True)
    with pytest.raises(SystemExit, match="TP2 spawn bootstrap failed"):
        bootstrap(args, tp2=True, fail=True)


@pytest.mark.skipif(os.name != "posix", reason="Slurm uses POSIX spawn")
@pytest.mark.parametrize("mode", ["control", "enabled", "broken"])
def test_real_spawn_imports_before_unpickling(tmp_path, mode):
    # Let CPython construct its own command. Redirect only the marker into
    # the test directory; neither the real torch nor a device is needed.
    marker = tmp_path / "spawned"
    block = embedded_bootstrap().replace('"/tmp/registry-bootstrap/spawned"', repr(str(marker)))
    (tmp_path / "sitecustomize.py").write_text(block)
    (tmp_path / "torch.py").write_text(
        'raise ImportError("synthetic failure")' if mode == "broken" else "stand_in = True"
    )
    (tmp_path / "target.py").write_text(
        """import sys
from pathlib import Path

# This module is imported while unpickling the process target.
early = getattr(sys.modules.get("torch"), "stand_in", False)

def record():
    Path("observed").write_text(str(early))
"""
    )
    (tmp_path / "parent.py").write_text(
        """import multiprocessing
import sys
from target import record

if __name__ == "__main__":
    assert "torch" not in sys.modules
    child = multiprocessing.get_context("spawn").Process(target=record)
    child.start()
    child.join(10)
    if child.is_alive():
        child.kill()
        child.join()
        raise RuntimeError("spawn timed out")
    sys.exit(child.exitcode)
"""
    )
    env = dict(PYTHONPATH=str(tmp_path), PYTHONNOUSERSITE="1", PATH=os.defpath)
    if mode != "control":
        env["CDNA2_TP2_BOOTSTRAP"] = "1"
    result = subprocess.run(
        [sys.executable, "-B", "parent.py"], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=20
    )
    observed = tmp_path / "observed"
    if mode == "broken":
        assert result.returncode != 0 and "TP2 spawn bootstrap failed" in result.stderr
        assert not observed.exists()
    else:
        assert result.returncode == 0, result.stderr
        assert observed.read_text() == str(mode == "enabled")
    if mode == "enabled":
        assert marker.read_text() == "torch-first\n"
    else:
        assert not marker.exists()


def test_probe_requires_selected_tp_and_spawn_evidence():
    worker = WORKER.read_text()
    start = worker.index("mkdir /tmp/registry-bootstrap")
    assert worker.index("python -m pip install") < start
    export = worker.index('export PYTHONPATH="/tmp/registry-bootstrap:$PYTHONPATH"')
    test = worker.index("python -m pytest -q --tier gpu --tp 2")
    marker = worker.index("grep -qx 'torch-first' /tmp/registry-bootstrap/spawned")
    assert start < export < test < marker < worker.index("TP2_PASS")
    assert "MI250" not in worker and "== MI210" in worker


def test_real_registry_child_import_order(tmp_path):
    (tmp_path / "sitecustomize.py").write_text(embedded_bootstrap())
    (tmp_path / "torch.py").write_text("stand_in = True")
    package = tmp_path / "vllm/model_executor/models"
    package.mkdir(parents=True)
    for directory in (package, package.parent, package.parent.parent):
        (directory / "__init__.py").touch()
    (package / "registry.py").write_text("import sys\nassert sys.modules['torch'].stand_in\n")
    subprocess.run(
        [sys.executable, "-m", REGISTRY],
        cwd=tmp_path,
        env=dict(
            PYTHONPATH=str(tmp_path), PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", PATH=os.defpath
        ),
        timeout=20,
        check=True,
    )
