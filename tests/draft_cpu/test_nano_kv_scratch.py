import sys

import pytest
import torch

from scripts.nano_kv_scratch import Workspace, baseline, fixture, main, parity_only, screen, verify
from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu


def test_exact_and_stable_storage_across_reuse():
    rng = torch.Generator().manual_seed(4)
    _, lut = fixture(1, 16, "cpu")
    workspace = Workspace(lut, 4 * 2048)
    addresses = (workspace.index.data_ptr(), workspace.values.data_ptr())
    for n, width in ((1, 16), (4, 2048), (3, 257), (8, 512), (1, 128)):
        values = torch.randn(n * width, 512, generator=rng).to(cpu.BF)
        packed = cpu.fp8_rows(values).view(n, width, 528)
        saved = packed.clone()
        ref = cpu.unpack_rows(packed.view(-1, 528)).view(n, width, 512)
        result = workspace.expand(packed)
        assert result.is_contiguous() and torch.equal(ref.view(torch.int32), result.view(torch.int32))
        assert torch.equal(packed, saved)
        assert addresses == (workspace.index.data_ptr(), result.data_ptr())


def test_no_alias_between_independent_owners():
    rows, lut = fixture(1, 128, "cpu")
    a, b = Workspace(lut, 128), Workspace(lut, 128)
    result = a.expand(rows)
    other = b.expand(rows.flip(1))
    assert result.data_ptr() != other.data_ptr() and torch.equal(result, baseline(rows, lut))
    assert torch.equal(other, result.flip(1))


def test_reject_invalid_rows_and_nonfinite_control():
    rows, lut = fixture(2, 32, "cpu")
    scratch = Workspace(lut, 32)
    for data in (rows, rows[:1, :, :512], rows[:1].float(), rows[:, ::2], rows[:0]):
        with pytest.raises(ValueError):
            scratch.expand(data)
    with pytest.raises(ValueError):
        Workspace(lut[:-1], 16)
    rows[1, 0, 0] = 127
    with pytest.raises(ValueError, match="Nonfinite"):
        verify(rows, lut)


def test_parity_diagnostic_checks_reuse_against_host(monkeypatch):
    rows, lut = fixture(1, 16, "cpu")
    parity_only(rows, lut, "cpu")
    original = Workspace.expand
    calls = 0

    def corrupt(self, data):
        nonlocal calls
        calls += 1
        output = original(self, data)
        if calls == 2:
            output[0, -1, 0] = -0.0
        return output

    monkeypatch.setattr(Workspace, "expand", corrupt)
    with pytest.raises(ValueError, match="Diagnostic expansion"):
        parity_only(rows, lut, "cpu")


def test_paired_orders_and_samples():
    reports = screen(*fixture(1, 64, "cpu"), repeats=3)
    assert [[r["arm"] for r in order] for order in reports] == [
        ["control", "scratch"],
        ["scratch", "control"],
    ]
    for order in reports:
        for r in order:
            assert r["count"] == 3 and 0 < r["min_ns"] <= r["median_ns"] <= r["max_ns"]


@pytest.mark.parametrize("fault", ["warmup", "transient", "mutated"])
def test_each_timed_workspace_checks_actual_samples(monkeypatch, fault):
    calls = 0
    original = Workspace.expand

    def faulty(self, rows):
        nonlocal calls
        calls += 1
        values = original(self, rows)
        # Calls 1 and 2 are the preflight on a different workspace.
        if (fault == "warmup" and calls == 3) or (fault == "transient" and calls == 5):
            values[0, 0, 0] = -0.0  # signed zero compares equal numerically
        if fault == "mutated" and calls == 4:
            self.lut[127] = 0.0  # reserved NaN code, unused by the fixture
        return values

    monkeypatch.setattr(Workspace, "expand", faulty)
    reason = {"warmup": "Warmup", "transient": "Timed", "mutated": "Modified"}[fault]
    with pytest.raises(ValueError, match=reason):
        screen(*fixture(1, 64, "cpu"), repeats=3)


def test_reject_unallocated_device_before_probe(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["nano_kv_scratch", "--slurm-gfx90a"])
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: pytest.fail("unexpected device probe"))
    with pytest.raises(RuntimeError, match="allocated"):
        main()
