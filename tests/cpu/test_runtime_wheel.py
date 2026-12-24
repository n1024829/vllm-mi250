import hashlib
from zipfile import ZipFile

import pytest

from scripts.runtime_wheel import PACKAGE, verify


@pytest.fixture
def inputs(tmp_path):
    source = tmp_path / "source"
    installed = tmp_path / "installed"
    wheel = tmp_path / "fixture.whl"
    files = {"__init__.py": b"", "data/runtime.lock.json": b"{}", "module.py": b"x = 1"}
    with ZipFile(wheel, "w") as archive:
        for name, data in files.items():
            archive.writestr(f"{PACKAGE}/{name}", data)
            for root in (source, installed):
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_bytes(data)
    return source, installed, wheel, hashlib.sha256(wheel.read_bytes()).hexdigest()


def test_requires_distinct_matching_install(inputs):
    source, installed, wheel, digest = inputs
    assert verify(*inputs) == 3
    with pytest.raises(ValueError, match="Source tree"):
        verify(source, source, wheel, digest)
    with pytest.raises(ValueError, match="digest"):
        verify(source, installed, wheel, "0" * 64)


@pytest.mark.parametrize("index", [0, 1])
def test_reject_stale_module_or_lock(inputs, index):
    root = inputs[index]
    (root / "data/runtime.lock.json").write_bytes(b"other")
    with pytest.raises(ValueError, match="bytes"):
        verify(*inputs)
    (root / "old.py").write_bytes(b"")
    with pytest.raises(ValueError, match="file sets"):
        verify(*inputs)


def test_duplicate_wheel_entry_cannot_mask_drift(inputs):
    source, installed, wheel, _ = inputs
    with ZipFile(wheel, "a") as archive, pytest.warns(UserWarning, match="Duplicate"):
        archive.writestr(f"{PACKAGE}/module.py", b"x = 1")
    with pytest.raises(ValueError, match="duplicates"):
        verify(source, installed, wheel, hashlib.sha256(wheel.read_bytes()).hexdigest())
