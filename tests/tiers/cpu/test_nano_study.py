"""No ROCm imports or device accesses are needed to test the Nano handoff."""
from types import SimpleNamespace
import sys

import pytest

from cdna2.io import atomic, save, sha
from scripts.mi210 import nano_study as nano


def test_rocm_compiler_pin(monkeypatch):
    module = SimpleNamespace(__version__="3.8.0")
    monkeypatch.setitem(sys.modules, "triton", module)
    monkeypatch.setattr(nano, "version", {"triton": "3.8.0+git669b31ac.rocm10.1.0"}.__getitem__)
    assert tuple(nano.check_triton().values()) == nano.ROCM_TRITON
    module.__version__ = "3.9.0"
    with pytest.raises(ValueError, match="ROCm Triton"):
        nano.check_triton()
    module.__version__ = "3.8.0"
    monkeypatch.setattr(nano, "version", lambda _: "3.8.0")
    with pytest.raises(ValueError, match="ROCm Triton"):
        nano.check_triton()


def test_budget_keeps_setup_and_shutdown_protected():
    assert sum(nano.LIMITS.values()) == 20*60
    assert nano.TOTAL == 30*60 and nano.RESERVE == 75*60
    start = 1000
    end = start + nano.RESERVE + nano.TOTAL
    assert nano.deadline(start, end+1, start+599) == start+nano.TOTAL
    for stop, now in [(end, start), (end+1, start+600), (end+1, start-1), (float("inf"), start)]:
        with pytest.raises(ValueError):
            nano.deadline(start, stop, now)


@pytest.mark.parametrize("status,synthetic", [("complete", True), ("failed", False), ("partial", False)])
def test_reject_bad_parent_before_touching_device(tmp_path, monkeypatch, status, synthetic):
    parent = tmp_path/"mini.json"
    save(parent, dict(status=status, synthetic=synthetic))
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRITON_INTERPRET", "0")
    monkeypatch.setattr(nano, "os", SimpleNamespace(name="posix", environ=nano.os.environ))
    monkeypatch.setattr(nano.components, "gpu", lambda: pytest.fail("unexpected GPU access"))
    args = SimpleNamespace(mode="device", start=nano.time.time(), end=nano.time.time()+7200,
                           mini=parent, summary_sha256=sha(parent))
    with pytest.raises(ValueError, match="completed device study"):
        nano.run(args)


def test_rehearsal_cannot_pass_for_device_and_edited_receipt_is_rejected(tmp_path):
    path = tmp_path/"summary.json"
    save(path, dict(status="rehearsed", device_execution=False, inputs=nano.INPUTS))
    atomic(tmp_path/"summary.sha256", sha(path)+"  summary.json\n")
    with pytest.raises(ValueError, match="device evidence"):
        nano.audit(tmp_path)
    save(path, dict(status="complete"))
    with pytest.raises(ValueError, match="Changed"):
        nano.audit(tmp_path)


def test_input_manifest_is_pinned_before_loading_data(tmp_path):
    save(tmp_path/"inputs.json", dict(model="flash"))
    with pytest.raises(ValueError, match="Changed"):
        nano.load_inputs(None, tmp_path, tmp_path/"no-head")
