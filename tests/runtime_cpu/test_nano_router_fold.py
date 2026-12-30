"""Offline compilation and ordered arithmetic checks for the one-row Nano router."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("aligned", [False, True])
def test_router_fold_isa(aligned):
    from scripts import nano_router_fold as fold
    from tests.runtime_cpu.test_nano_experiments import compile_kernel

    router = fold.router
    constants = dict(HIGH=router._HIGH, LOW=router._LOW, POLY=router._POLY)
    compile_kernel(fold._parts, dict(X="*bf16", W="*bf16", Parts="*fp32"), {}, fold.OPTIONS, aligned=aligned)
    signature = dict(Parts="*fp32", Bias="*fp32", Gains="*fp32", Ids="*i32")
    compile_kernel(fold._finish, dict(**signature, Audit="*fp32"), constants, fold.OPTIONS, aligned=aligned)
    compile_kernel(fold._finish, signature, dict(**constants, Audit=None), fold.OPTIONS, aligned=aligned)


def test_router_fold_interpreter():
    root = Path(__file__).resolve().parents[2]
    pythonpath = os.pathsep.join(filter(None, [str(root), os.environ.get("PYTHONPATH")]))
    subprocess.run(
        [sys.executable, str(root / "tests/helpers/nano_router_fold.py")],
        env={**os.environ, "PYTHONPATH": pythonpath, "TRITON_INTERPRET": "1"},
        timeout=120,
        check=True,
    )
