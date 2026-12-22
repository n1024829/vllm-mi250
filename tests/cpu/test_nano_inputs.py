import shutil

import pytest

from scripts import nano_inputs
from vllm_cdna2.io import read, sha


def test_config_matches_plan_and_preserves_local_files(tmp_path):
    config = nano_inputs.check()
    nano_inputs.ensure_config(tmp_path, config)
    path = tmp_path / "config.json"
    assert sha(path) == read(nano_inputs.INPUTS / "nano-plan.json")["config_sha256"]
    nano_inputs.ensure_config(tmp_path, config)
    path.write_bytes(b"local")
    with pytest.raises(ValueError, match="Wrong config"):
        nano_inputs.ensure_config(tmp_path, config)
    assert path.read_bytes() == b"local"


@pytest.mark.parametrize("name", ["nano-plan.json", "original.json", "reference.json"])
def test_reject_changed_fixture(tmp_path, name):
    inputs = shutil.copytree(nano_inputs.INPUTS, tmp_path / "fixtures")
    path = inputs / name
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError):
        nano_inputs.check(inputs)
