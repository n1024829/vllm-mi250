"""Verify the offline report without importing a runtime or the checkpoint."""
import pytest

from cdna2.io import save
from scripts.ergo_kernel_report import aggregate, builds


def test_compare_cached_compiler_evidence(tmp_path):
    record = dict(target="hip:gfx90a:64", triton="3.9.0", device_execution=False,
                  kernels={"up": dict(stats=dict(spill_free=False))}, sources={})
    for name in ("build1", "build2"):
        directory = tmp_path / name
        save(directory / "manifest.json", record)
        for ext in ("hsaco", "amdgcn", "llir", "ttgir", "ttir"):
            (directory / ("up." + ext)).write_bytes(b"same")
    assert builds(tmp_path, "build", 1)[1]["spills"] == ["up"]
    with pytest.raises(ValueError, match="build"):
        builds(tmp_path, "build", 2)
    (tmp_path / "build1/up.hsaco").write_bytes(b"different")
    with pytest.raises(ValueError, match="up.hsaco"):
        builds(tmp_path, "build", 1)


def test_global_error_uses_all_elements_and_flags_missing_data():
    row = dict(words=1, different=1, squared_error=4, squared_target=16, max_abs=2)
    other = dict(words=9, different=0, squared_error=0, squared_target=84, max_abs=0)
    report = aggregate([row, other])
    assert report == dict(words=10, different=1, fraction=.1, relative_l2=.2, max_abs=2)
    assert aggregate([dict(row, squared_target=0)])["relative_l2"] is None
    with pytest.raises(ValueError, match="error metrics"):
        aggregate([])
