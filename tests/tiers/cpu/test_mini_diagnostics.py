"""Offline checks for the optional Mini device investigations."""
from copy import deepcopy
from pathlib import Path
import runpy

import pytest

from cdna2.io import digest
from inkling_helpers import mini_probe as probe
from scripts.mi210 import diagnostics as diag


@pytest.mark.parametrize("budgets", [False, True])
def test_independent_diagnostics(budgets):
    root = Path(__file__).parents[3]
    original = runpy.run_path(str(root / "scripts/parity-handoff.py"))["plan"](root)
    base = {j["name"]: j for j in original}
    initial = deepcopy(base)
    reason = dict(name="reasoning", argv=["probe", "--thinking-budgets" if budgets else "--scores"],
                  needs=["register"])
    jobs = diag.profile(base, reason, True)
    assert base == initial and "--cutoffs" not in reason["argv"]
    assert len(jobs) == 23 and jobs["reasoning"]["needs"] == ["gpu"]
    if budgets:
        assert jobs["reasoning"]["argv"] == ["probe", "--thinking-budgets"]
        with pytest.raises(ValueError):
            diag.profile(base, reason, False)
        for flag in ("--cutoffs", "--scores", "--arm"):
            with pytest.raises(ValueError):
                diag.profile(base, dict(reason, argv=[*reason["argv"], flag]), True)
    else:
        assert jobs["reasoning"]["argv"] == ["probe", "--scores", "--cutoffs"]
        short = diag.profile(base, reason, False)
        assert len(short) == 11 and not set(short).intersection({"smoke", "eager", "graph"})
    assert jobs["smoke"]["needs"] == base["smoke"]["needs"] + ["reasoning"]
    assert all(jobs[k] == v for k, v in base.items() if k != "smoke")

    def blocked(failed):
        done = {}
        for name, job in jobs.items():
            assert set(job["needs"]) <= done.keys()
            done[name] = name != failed and all(done[n] for n in job["needs"])
        return {k for k, passed in done.items() if not passed}

    assert blocked("reasoning") == {"reasoning", "smoke", "eager", "graph"}
    assert blocked("probe-control") == {*diag.PROBES, "tiles"}
    assert blocked("probe-A") == {"probe-A"}
    assert blocked("register") == set(jobs) - {"runtime_cpu"}
    for failure in ("gpu", "witness", "model-eager", "model-decode-graph", "trace-graph-check"):
        assert {"smoke", "eager", "graph"} <= blocked(failure)
    with pytest.raises(ValueError):
        diag.profile(base, reason, "true")


@pytest.mark.parametrize("match", [True, False])
def test_raw_cutoff_replay(monkeypatch, match):
    key = "tool/none"
    prompt, ids = [5] * 26, [7] * 128
    monkeypatch.setitem(probe.LOCKS, key + "/original", dict(prompt=digest(prompt), budget=128))
    body = probe.cutoff_request(prompt, ids)
    assert body["prompt"] == prompt + ids[:-8] and body["max_tokens"] == 136
    replay = [7] * 8 + [probe.END, probe.MODEL, probe.TEXT, 12345, probe.END, probe.EOS]
    if not match:
        replay[3] = 6
    choice = dict(prompt_token_ids=body["prompt"], token_ids=replay, finish_reason="stop")
    raw = dict(choices=[choice], usage=dict(prompt_tokens=len(body["prompt"]), completion_tokens=len(replay)))
    result = probe.cutoff_summary(key, prompt, ids, raw)
    assert result["token_match"] is match and "complete" not in result and "verdict" not in result
    assert result["markers"] == ([[0, "end"], [1, "model"], [2, "text"], [4, "end"], [5, "eos"]]
                                 if match else None)
    assert "12345" not in str(result["markers"])
    with pytest.raises(ValueError):
        probe.cutoff_summary(key, prompt, ids[:-1], raw)
    with pytest.raises(ValueError):
        probe.cutoff_request(prompt, ids + [probe.EOS])
    choice["finish_reason"] = "length"
    with pytest.raises(ValueError):
        probe.cutoff_summary(key, prompt, ids, raw)
    choice["finish_reason"] = "stop"
    choice["prompt_token_ids"] = [6]
    with pytest.raises(ValueError):
        probe.cutoff_summary(key, prompt, ids, raw)


def test_tile_checks():
    config = dict(build_sha256="site", schedule=True)
    records = []
    for layer in (0, 20):
        for projection in ("w13", "w2"):
            for n in (1, 2, 16, 512):
                keys = ["grouped", "selected", "stages-2", "stages-3", "waves-2", "waves-3", "waves-4"]
                if layer == 0 and n == 1:
                    keys.append("waves-3-nv16")
                records.append(dict(layer=layer, projection=projection, tokens=n, seed=20261212,
                                    format="nvfp4" if not layer else "mxfp8", solo_vs_batch=n > 1,
                                    samples_ms={k: [1.0] * 12 for k in keys},
                                    median_ms=dict.fromkeys(keys, 1.0), rejected={"kpack-2": {}}))
    assert diag.check_tiles(config, records, "site")["count"] == 16
    for data in (records[:-1], [*records, records[0]], records[::-1]):
        with pytest.raises(ValueError):
            diag.check_tiles(config, data, "site")
    with pytest.raises(ValueError):
        diag.check_tiles(config, records, "stale")
    records[0]["samples_ms"]["waves-3"][0] = float("nan")
    with pytest.raises(ValueError):
        diag.check_tiles(config, records, "site")
    records[0]["samples_ms"]["waves-3"][0] = 1.0
    records[0]["rejected"]["waves-3-nv16"] = {}
    with pytest.raises(ValueError):
        diag.check_tiles(config, records, "site")
