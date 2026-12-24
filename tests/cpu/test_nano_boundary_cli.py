import sys

import pytest

from vllm_cdna2.models.mistral5_nano import prefill_boundary


def test_export_and_device_are_mutually_exclusive(monkeypatch, tmp_path):
    path = tmp_path / "fixture"
    monkeypatch.setattr(sys, "argv", ["probe", "--gfx90a", "--export", str(path)])
    with pytest.raises(SystemExit) as err:
        prefill_boundary.main()
    assert err.value.code == 2
    assert not path.exists()
