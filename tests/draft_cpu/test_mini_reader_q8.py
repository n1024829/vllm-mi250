"""Contracts for the isolated Q8 stock compiler and clearing study."""

from types import SimpleNamespace

import pytest
import torch

from scripts import mini_reader_build, mini_reader_device
from scripts import mini_reader_q8 as study


def test_only_value_strides_change():
    params = ["stride_" + x for x in ("kb", "kp", "kh", "vb", "vp", "vh")]
    src = "def _rel_attention_kernel(\n" + "".join(f"    {p},\n" for p in params) + "):\n    pass\n"
    for arm in ("control", "q8"):
        assert study.ValueStrides.reconstruct(src, arm, 12) == mini_reader_build.reconstruct(src, arm, 12)
    original, constants = mini_reader_build.reconstruct(src, "q8", 12)
    changed, more = study.ValueStrides.reconstruct(src, "q8v", 12)
    expected = original.replace("_reader_q8(", "_reader_q8v(")
    assert more == dict(constants, stride_vb=65536, stride_vp=256, stride_vh=8192)
    for p in params[3:]:
        expected = expected.replace(f"    {p},", f"    {p}: tl.constexpr,")
    assert expected == changed
    with pytest.raises(ValueError):
        study.ValueStrides.reconstruct(src.replace("stride_vh", "other"), "q8v", 12)


@pytest.mark.parametrize("count", (1, 2, 4))
def test_compact_stride_and_truncation(count):
    table = torch.full((count, 8217), -1, dtype=torch.int32)
    table[:, :128] = torch.arange(count * 128).view(count, 128)
    small = study.compact_table(table)
    assert small.stride() == (128, 1)
    assert torch.equal(small, table[:, :128])
    table[-1, 128] = 9
    with pytest.raises(ValueError, match="truncate"):
        study.compact_table(table)


@pytest.mark.parametrize("stock", (False, True))
def test_matrix_and_pairs(stock):
    cases = list(study.plan(mini_reader_device.CHECKS))
    assert len({c.key for c in cases}) == len(cases) == 38
    assert {c.name for c in cases if not c.compact} >= study.REFERENCE.keys()
    assert sum(c.compact for c in cases) == 17
    for case in cases:
        assert all(0 < n <= 8 and past + n <= (4096 if case.compact else 262928) for past, n in case.shape)
        arms = case.arms(stock)
        assert arms[0] == "control"
        assert len(arms) == len(set(arms))
        for full, suffix in zip(arms[1::2], arms[2::2], strict=True):
            assert suffix == full + "+suffix"
            assert mini_reader_device.dispatch(full) == mini_reader_device.dispatch(suffix)
            assert mini_reader_device.split_count(full, 13) == mini_reader_device.split_count(suffix, 13)
            assert ("+near" in full) == (len(case.shape) == 4)
            if stock:
                assert full.startswith("q8v+")


def test_control_change_blocks_measurement(tmp_path):
    output = torch.tensor([1], dtype=torch.bfloat16)
    measured = []
    data = [None] * 5 + [torch.full((1, 8217), -1, dtype=torch.int32)]

    def fixture(shape, shared):
        return data

    def check(ns, out, name, shape, arms):
        assert probe.fixture(shape, False)[5].size(1) == (128 if name.startswith("compact-") else 8217)
        return None, None, {"control": output}

    probe = SimpleNamespace(
        fixture=fixture,
        check_case=check,
        emit=lambda *a, **k: None,
        measure=lambda name, *a: measured.append(name),
    )
    controls = {}
    shape = ((512, 8),)
    study.run_case(probe, None, tmp_path, study.Case("tiny", shape, True), True, controls)
    output.fill_(2)
    with pytest.raises(ValueError, match="Q16 changed"):
        study.run_case(probe, None, tmp_path, study.Case("tiny", shape), False, controls)
    assert probe.fixture is fixture
    assert measured == ["compact-tiny"]
    with pytest.raises(ValueError, match="Unsupported"):
        study.run_case(probe, None, tmp_path, study.Case("oversize", ((512, 9),)), True, controls)
