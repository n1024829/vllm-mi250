import json
import subprocess
import sys
from collections import Counter

import pytest

from vllm_cdna2.models.mistral5_nano import kernel_search as search
from vllm_cdna2.models.mistral5_nano import search_compile as compiler


def test_search_without_runtime():
    code = """
import sys, json
from vllm_cdna2.models.mistral5_nano.kernel_search import screen
print(json.dumps(screen()))
assert not {"triton", "torch", "vllm"}.intersection(sys.modules)
"""
    result = json.loads(subprocess.check_output([sys.executable, "-c", code]))
    assert result["evidence"] == "geometry_only" and result["compiler"] is None
    assert result["device_execution"] is False
    assert result["plans_per_workload"] == 6912
    assert len(result["parameters"]) == 35
    assert result["sources"] and all(len(h) == 64 for h in result["sources"].values())
    assert "gfx1201_compile_only" not in result
    assert result == json.loads(json.dumps(search.screen()))


@pytest.mark.parametrize("limit", [10, 12, 15])
def test_budget_and_independent_rankings(limit):
    results = search.screen(limit)["rankings"]
    a, b = (results[tag]["finalists"] for tag in ("c1", "c4"))
    assert a[0]["rank"] == b[0]["rank"] == 1
    assert a[0]["plan"] != b[0]["plan"]
    assert {f["plan"] for f in a} == {f["plan"] for f in b}
    for tag, entries in (("c1", a), ("c4", b)):
        assert len(entries) == len({f["plan"] for f in entries}) == 2 * limit
        assert Counter(f["nominated_by"] for f in entries) == {"c1": limit, "c4": limit}
        assert all(f["plan"] != search.BASELINE for f in entries)
        assert entries == sorted(entries, key=lambda f: f["rank"])
        assert results[tag]["eligible"] == 6911
        for i in range(5):
            assert len({f["plan"][i] for f in entries}) > 1


def test_geometry_and_repetition():
    c = search.CHOICES
    assert search.launches(c["gdp-w2"], 4) == ((24, 4), 12)
    assert search.launches(c["w1-w1-b16"], 4) == ((10, 256), 4)
    assert search.launches(c["w2-w4-b64"], 4) == ((10, 12), 4)
    for name in ("score-w4", "mix-w2"):
        for rows in (1, 4):
            assert search.launches(c[name], rows) == ((rows, 16), 1)
    with pytest.raises(ValueError):
        search.launches(c["score-w4"], 2)
    with pytest.raises(ValueError):
        search.launches(search.Choice("w1", 1, 128), 1)
    for invalid in (9, 16, 12.0):
        with pytest.raises(ValueError):
            search.screen(invalid)
    with pytest.raises(ValueError):
        search.screen(radeon=True)


def test_rejection_and_diagnostic_isolation(monkeypatch):
    verdicts = dict.fromkeys(search.CHOICES, True)
    verdicts["w2-w4-b64"] = False

    def compile_choice(choice, arch="gfx90a"):
        if arch == "gfx1201" or choice.name == "mix-w2":
            raise RuntimeError("unavailable")
        assert choice.name != "w2-w4-b64"
        return dict(spills=int(choice.name == "score-w1"), scratch=0, lds=0)

    monkeypatch.setattr(compiler, "compile_choice", compile_choice)
    monkeypatch.setattr(compiler, "verify_grid", lambda: (*compiler.filter_grid(verdicts), {}))
    result = search.screen(verify=True, radeon=True)
    assert result["rankings"] == search.screen(verify=True)["rankings"]
    assert all("error" in item for item in result["gfx1201_compile_only"].values())
    assert set(result["rejected"]) == {"mix-w2", "score-w1", "w2-w4-b64"}
    assert "score-w1" in result["control"]
    for entry in result["rankings"]["c4"]["finalists"]:
        assert not set(entry["plan"]).intersection(result["rejected"])
    verdicts["gdp-w1"] = False
    with pytest.raises(ValueError, match="Control"):
        compiler.filter_grid(verdicts)
    with pytest.raises(ValueError, match="Incomplete"):
        compiler.filter_grid({})


def test_target_metadata_required():
    asm = "gfx90a\n.wavefront_size: 64\n"
    with pytest.raises(ValueError, match="Missing"):
        compiler.inspect(asm, "gfx90a", 64)
    with pytest.raises(ValueError, match="Target"):
        compiler.inspect(asm, "gfx1201", 32)
