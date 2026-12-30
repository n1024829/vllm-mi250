"""Small tagged pages test the actual placement routine without importing GPU kernels."""

from itertools import combinations

import pytest
import torch

from scripts import mini_reader_sharing as sharing


def test_plan_has_distinct_controls():
    cases = list(sharing.plan())
    assert len({c.name for c in cases}) == len(cases) == 25
    assert {c.pages for c in cases if c.name.startswith("dense-")} == {
        0,
        2048,
        4096,
        5120,
        6144,
        7168,
        7680,
        8191,
        8192,
    }
    assert {c.owners for c in cases} == {"ABCD", "AAAA", "AABB", "ABAB", "AAAB"}


@pytest.mark.parametrize("owners", ("AAAA", "AABB", "ABAB", "AAAB"))
@pytest.mark.parametrize("ordered", (False, True))
@pytest.mark.parametrize("shared", (0, 129, 131))
def test_prefix_aliases_preserve_every_logical_value(owners, ordered, shared):
    width = 131
    pages = 4 * (width + 2)
    table = torch.randperm(pages, generator=torch.Generator().manual_seed(7), dtype=torch.int32).reshape(
        4, -1
    )
    kv = torch.arange((pages + 1) * 4).reshape(-1, 4).bfloat16()
    kv[:, 0] = torch.arange(pages + 1) % 127
    kv[-1].fill_(torch.nan)
    before = table.clone()
    original = kv[before.long()].clone()
    sharing.place(kv, table, sharing.Case("tiny", shared, owners, ordered=ordered), width)
    assert torch.equal(table[:, width:], before[:, width:])
    assert torch.equal(kv[table[:, width:].long()], original[:, width:])
    assert torch.equal(kv[table[:, :width].long()], original[:1, :width].expand(4, -1, -1))
    assert torch.isnan(kv[-1]).all()
    if ordered:
        assert torch.equal(table[0, :width], before[0, :width].sort().values)
    for a, b in combinations(range(4), 2):
        equal = (torch.arange(width) < shared) & (owners[a] == owners[b])
        assert torch.equal(table[a, :width] == table[b, :width], equal)


@pytest.mark.parametrize("bad", (-1, 0, 12))
def test_poison_duplicate_and_reserved_page_rejected(bad):
    table = torch.arange(12).reshape(4, 3)
    table[1, 2] = bad
    with pytest.raises(ValueError):
        sharing.place(torch.zeros(13, 1), table, sharing.Case("invalid", 2), 3)


def test_wrong_probe_rejected_before_import(monkeypatch):
    monkeypatch.setattr(sharing, "find_spec", lambda name: None)
    with pytest.raises(ValueError, match="Expected mini_reader_device"):
        sharing.probe_modules()


def test_output_drift_blocks_timing_and_restores_fixture(monkeypatch, tmp_path):
    from types import SimpleNamespace

    data = object()
    seen = []
    output = torch.tensor([1], dtype=torch.bfloat16)

    def fixture(shape, shared):
        return data

    def check(ns, out, name, shape, arms):
        assert probe.fixture(shape, False) is data
        assert arms == ("control", "q8+near+suffix", "kq16_fma+near+suffix")
        return None, None, {"control": output}

    probe = SimpleNamespace(
        CHECKS={"burst": ((262186, 8), (262184, 8))},
        fixture=fixture,
        check_case=check,
        emit=lambda *a, **k: None,
        measure=lambda name, *a: seen.append(name),
    )
    monkeypatch.setattr(sharing, "prepare", lambda data, case: None)
    controls = {}
    sharing.run_case(probe, None, tmp_path, sharing.Case("private", 0), controls)
    output.fill_(2)
    with pytest.raises(ValueError, match="Logical output changed"):
        sharing.run_case(probe, None, tmp_path, sharing.Case("shared", 8192), controls)
    assert seen == ["private"]
    assert probe.fixture is fixture
