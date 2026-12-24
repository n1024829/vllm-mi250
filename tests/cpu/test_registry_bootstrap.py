"""Exercise the embedded child bootstrap without importing the real GPU runtime."""

import builtins
from types import SimpleNamespace

import pytest

from scripts import pr_night

REGISTRY = "vllm.model_executor.models.registry"


def bootstrap(args, fail=False):
    worker = pr_night.WORKER.read_text()
    block = worker.split("<<'REGISTRY_BOOTSTRAP'\n", 1)[1].split("\nREGISTRY_BOOTSTRAP\n", 1)[0]
    imports = []

    def fake_import(name, *unused):
        if name == "sys":
            return SimpleNamespace(orig_argv=["python", *args])
        imports.append(name)
        if fail:
            raise ImportError(name)
        return SimpleNamespace()

    exec(block, {"__builtins__": {**vars(builtins), "__import__": fake_import}})
    return imports


def test_order_is_scoped_to_registry_child():
    assert bootstrap(["-m", REGISTRY]) == ["torch"]
    for args in ([], ["-m", "pytest"], ["-c", "pass"], [REGISTRY], ["-m", REGISTRY, "extra"]):
        assert not bootstrap(args)
    with pytest.raises(SystemExit, match="Cold registry bootstrap failed"):
        bootstrap(["-m", REGISTRY], fail=True)


def test_cpu_checks_and_package_install_precede_bootstrap():
    worker = pr_night.WORKER.read_text()
    start = worker.index("mkdir /tmp/registry-bootstrap")
    assert worker.index("python -m pip install") < worker.index("exit 0\nfi") < start
    export = worker.index('export PYTHONPATH="/tmp/registry-bootstrap:$PYTHONPATH"')
    assert start < export < worker.index("PR_NIGHT_STARTED")
