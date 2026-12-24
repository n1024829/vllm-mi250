"""Exercise the embedded child bootstrap without importing the real GPU runtime."""

import builtins
import re
from types import SimpleNamespace
from unittest.mock import mock_open

import pytest

from scripts import pr_night

REGISTRY = "vllm.model_executor.models.registry"


def bootstrap(args, fail=False, tp2=False):
    worker = pr_night.WORKER.read_text()
    block = worker.split("<<'REGISTRY_BOOTSTRAP'\n", 1)[1].split("\nREGISTRY_BOOTSTRAP\n", 1)[0]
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


def test_cpu_checks_and_package_install_precede_bootstrap():
    worker = pr_night.WORKER.read_text()
    start = worker.index("mkdir /tmp/registry-bootstrap")
    assert worker.index("python -m pip install") < worker.index("exit 0\nfi") < start
    export = worker.index('export PYTHONPATH="/tmp/registry-bootstrap:$PYTHONPATH"')
    assert start < export < worker.index("PR_NIGHT_STARTED")
