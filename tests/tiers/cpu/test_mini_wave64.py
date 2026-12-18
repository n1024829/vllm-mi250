"""Regression checks for the private, separate router experiment."""
from copy import deepcopy
from itertools import permutations

import pytest

from cdna2.models import ROOT
from scripts import mini_wave64_bench as bench, mini_wave64_sites as sites
from scripts.mini_wave64_dry import dispatch
from scripts.mini_wave64_device import supervised


def test_staged_router_branch_and_fallback(tmp_path):
    parent = ROOT/"plugin"
    assert dispatch(dict(router="bf16", site=parent)) == 8
    for arm in sites.ARMS[1:]:
        trial = tmp_path/arm
        changes = sites.changes(parent, arm)
        assert set(changes) == {sites.MOE, sites.OPS}
        for name, content in changes.items():
            path = trial/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        assert dispatch(dict(router=arm, site=trial)) == 8
    with pytest.raises(ValueError):
        sites.changes(parent, "bf16")


def samples():
    return [dict(order=list(order), us=dict(bf16=4., argmax=2., packed=8.)) for order in bench.ORDERS]


def test_balanced_timings_and_gate():
    assert all(bench.ORDERS.count(order) == 3 for order in permutations(sites.ARMS))
    stats = bench.summarize(samples())
    assert stats["argmax"]["median_paired_speedup"] == 2.
    assert stats["packed"]["median_paired_speedup"] == .5
    case = dict(stats=stats, samples=samples(), parity=["eager", "graph", "changed", "restored"])
    result = dict(manifest="test", status="complete", device_execution=True,
                  device=dict(name="MI210", arch="gfx90a", triton="3.8.0",
                              triton_build="3.8.0+git669b31ac.rocm10.1.0"),
                  visits=48, repeats=4, tie_rows=128, cases={
                      f"{scope}/{n}": deepcopy(case) for scope in bench.SCOPES for n in bench.ROWS})
    bench.audit(result, "test")
    for bad in (dict(triton="3.9.0"), dict(triton_build="3.8.0")):
        with pytest.raises(ValueError):
            bench.audit(dict(result, device=dict(result["device"], **bad)), "test")
    with pytest.raises(ValueError):
        bench.audit(result, "other")
    for key, value in (("device_execution", False), ("tie_rows", 0), ("status", "failed")):
        with pytest.raises(ValueError):
            bench.audit(dict(result, **{key: value}), "test")
    for field, value in (("parity", ["eager"]), ("samples", samples()[1:]), ("stats", {})):
        changed = deepcopy(result)
        changed["cases"]["router/32"][field] = value
        with pytest.raises(ValueError):
            bench.audit(changed, "test")
    del result["cases"]["router/24"]
    with pytest.raises(ValueError):
        bench.audit(result, "test")


def test_device_compiler_is_distinct_from_desktop(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(bench, "version", lambda name: "3.8.0+git669b31ac.rocm10.1.0")
    bench.check_compiler(SimpleNamespace(__version__="3.8.0"))
    with pytest.raises(ValueError):
        bench.check_compiler(SimpleNamespace(__version__="3.9.0"))
    monkeypatch.setattr(bench, "version", lambda name: "3.8.0")
    with pytest.raises(ValueError):
        bench.check_compiler(SimpleNamespace(__version__="3.8.0"))


def test_unbalanced_or_invalid_event_times():
    for val in (0., -1., float("inf"), float("nan")):
        data = samples()
        data[0]["us"]["argmax"] = val
        with pytest.raises(ValueError):
            bench.summarize(data)
    with pytest.raises(ValueError):
        bench.summarize(samples()[::-1])


def test_device_rejects_short_budget_and_mixed_runs(tmp_path, monkeypatch):
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "0")
    for arm, order in (("micro", None), ("micro", 0), ("bf16", 0), ("mixed", 0)):
        with pytest.raises(ValueError):
            supervised(tmp_path/"result", end=1, manifest="test", arm=arm, order=order)
    assert not (tmp_path/"result").exists()
