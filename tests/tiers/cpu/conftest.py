"""Offline integration fixtures for the local plugin package."""
import pytest

from cdna2 import stage
from cdna2.io import read


@pytest.fixture(scope="session")
def stock_backend(tmp_path_factory):
    root = tmp_path_factory.mktemp("stock")
    stage.assemble(root)
    return stage.check_tree(root, "stock")


@pytest.fixture(scope="session")
def parity(tmp_path_factory):
    root = tmp_path_factory.mktemp("parity")
    stage.assemble(root, 2, "lut-32x128+lut-32x64", read(stage.ROOT / "scripts/mini-mi210-linear.json"), 3,
                   mini_parity=True)
    return stage.check_tree(root, "mini-parity")
