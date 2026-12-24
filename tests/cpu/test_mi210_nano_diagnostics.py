import hashlib
import subprocess
import sys
import time

import pytest

from scripts import mi210_nano_diagnostics as probe


def test_bounded_work():
    probe.checkpoint(10, 610, 800, 520, 710, boundary=True)
    with pytest.raises(probe.Yield):
        probe.checkpoint(10, 610, 800, 520, 711, boundary=True)
    probe.checkpoint(10, 610, 800, 609, 799)
    for deadline, wall, elapsed in ((611, 10, 0), (610, 9, 100), (610, 610, 700), (610, 400, 800)):
        with pytest.raises(RuntimeError, match="Deadline"):
            probe.checkpoint(10, deadline, 800, wall, elapsed, boundary=True)


def test_cpu_admission(tmp_path, monkeypatch):
    wheel = tmp_path / "bad.whl"
    wheel.write_bytes(b"broken")
    command = [
        sys.executable,
        probe.__file__,
        "--case",
        "graph",
        "--wheel",
        str(wheel),
        "--sha256",
        hashlib.sha256(b"bad").hexdigest(),
        "--stop-epoch",
        str(int(time.time() + 500)),
    ]

    def check(args, reason):
        p = subprocess.run([*command, *args], capture_output=True, text=True, timeout=20)
        assert p.returncode == 2 and reason in p.stderr and not p.stdout

    monkeypatch.setenv("VLLM_CDNA2_ENABLE", "0")
    check([], "--approved-synthetic")
    monkeypatch.setenv("VLLM_CDNA2_NANO_GRAPH_4K", "1")
    check(["--approved-synthetic"], "Inherited")
    monkeypatch.delenv("VLLM_CDNA2_NANO_GRAPH_4K")
    check(["--approved-synthetic"], "Wheel digest")
