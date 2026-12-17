"""Synthetic fixtures only. Keep the gate, shared checkers and serving path unchanged."""

from copy import deepcopy
from hashlib import sha256
import json
import math
import shutil
from statistics import median
from unittest.mock import patch
import xml.etree.ElementTree as ET
import zipfile

import pytest

from cdna2 import qualification, serve
from cdna2.io import digest, read, rows, save, save_rows, sha
from scripts import cpu_fusion as audit, fusion_bench as gate


def archive(tmp_path, direct, fault=None):
    job = "direct" if direct else "step-A"
    path = tmp_path / (job + ".zip")
    control, candidate = [0.06, 0.04]*10, [0.05]*20
    info = dict(arm="A", diagnostic=True, **({"vs_activation": True} if direct else {}))
    receipt = dict(info, vllm=digest("simulated"), build_sha256="1"*64)
    samples = [dict(info, layer=layer, format=fmt, tokens=t, seed=t+7794, exact=True, replay=True,
                    graph_repeats=16 if t <= 8 else 4,
                    samples_ms=dict(control=control, variant=candidate),
                    median_ms=dict(control=median(control), variant=median(candidate)))
               for layer, fmt in ((0, "nvfp4"), (20, "mxfp8")) for t in (1, 8, 16, 128)]
    name, meta = "server-4/components.jsonl", "server-4/receipt.json"
    detail = dict(diagnostic=True, count=8, calls_sha256=digest(receipt))
    if fault:
        fault(receipt, samples, detail)
    files = {
        name: "\n".join(map(json.dumps, samples)), meta: json.dumps(receipt),
        "status.json": json.dumps({job: dict(state="pass", code=0, detail=detail)}),
        "index.json": json.dumps(dict(malformed_or_large=[], raw={name: digest(samples), meta: digest(receipt)})),
    }
    checks = {k: sha256(v.encode()).hexdigest() for k, v in files.items()}
    with zipfile.ZipFile(path, "w") as z:
        for k, v in files.items():
            z.writestr(k, v)
        z.writestr("SHA256SUMS.json", json.dumps(checks))
    path.with_suffix(".zip.sha256").write_text(f"{sha(path)}  {path.name}\n")
    return path


@pytest.mark.parametrize("direct", [False, True])
def test_preserve_pairing_and_alternating_order(tmp_path, direct):
    result = audit.components(archive(tmp_path, direct), direct=direct)
    assert result["explicit_comparator"] is direct
    assert result["comparator"] == ("activation" if direct else "control")
    assert len(result["rows"]) == 8
    for row in result["rows"]:
        assert row["pairs"] == 20 and row["wins"] == 10
        assert (row["A_first_wins"], row["A_second_wins"]) == (0, 10)
        assert row["quartiles_us"] == pytest.approx([-10, 10])
        assert row["balanced_saving_us"] == pytest.approx(0.0)


@pytest.mark.parametrize("fault", [
    lambda d, r, s: d.pop("vs_activation"),
    lambda d, r, s: r[0].update(vs_activation=False),
    lambda d, r, s: r[0].update(synthetic=True),
    lambda d, r, s: r[0].update(arm="B"),
    lambda d, r, s: r[0].update(tokens=16),
    lambda d, r, s: r[1].update(graph_repeats=4),
    lambda d, r, s: r[2].update(exact=False),
    lambda d, r, s: r[3].update(replay=False),
    lambda d, r, s: r[4]["samples_ms"]["variant"].pop(),
    lambda d, r, s: r[5]["samples_ms"]["variant"].__setitem__(0, 0),
    lambda d, r, s: r[6]["median_ms"].update(variant=0.01),
    lambda d, r, s: r.pop(),
    lambda d, r, s: s.update(count=7),
])
def test_refuse_invalid_component_evidence(tmp_path, fault):
    with pytest.raises(ValueError):
        audit.components(archive(tmp_path, True, fault), direct=True)


def test_archive_and_member_checksums(tmp_path):
    path = archive(tmp_path, False)
    with zipfile.ZipFile(path, "a") as z:
        z.writestr("extra.json", "{}")
    with pytest.raises(ValueError, match="checksum"):
        audit.components(path, direct=False)
    path.with_suffix(".zip.sha256").write_text(f"{sha(path)}  {path.name}\n")
    with pytest.raises(ValueError, match="member"):
        audit.components(path, direct=False)


def test_sensitivity():
    budgets = audit.sensitivity()
    assert budgets["five_percent"]["target_tps"] == pytest.approx(37.317)
    assert budgets["five_percent"]["saving_ms"] == pytest.approx(1.339872)
    assert budgets["historical_measured"]["saving_ms"] == pytest.approx(1.548637)


@pytest.fixture(scope="module")
def dry(tmp_path_factory):
    out = tmp_path_factory.mktemp("fusion") / "A"
    with patch.object(serve, "serving", side_effect=AssertionError("CPU test opened a live server")):
        result = audit.rehearse(out)
    assert result["synthetic"] and not result["qualified"] and not result["verified_sites"]
    assert result["rejected"] >= 32 and result["statistics"]["pairs"] == 10
    return out


@pytest.mark.parametrize("metric,boundary,expected", [
    ("ratio", 1.05, [False, True, True]),
    ("ci_low", 1.0, [False, False, True]),
    ("ttft_ratio", 1.05, [True, True, False]),
])
def test_boundary_from_both_sides(dry, metric, boundary, expected):
    result = read(dry / "dry-run.json")["simulated_result"]
    values = (math.nextafter(boundary, 0), boundary, math.nextafter(boundary, math.inf))
    assert [qualification.performance(dict(result, **{metric: value}), [100, 105])
            for value in values] == expected
    assert not qualification.performance(dict(result, **{metric: math.nan}), [100, 105])


def test_equal_limits_and_faster_but_incorrect(dry, tmp_path):
    root = tmp_path / "test"
    shutil.copytree(dry, root)
    ids = read(root / "dry-run.json")["identities"]
    paths = [root / arm / "timing" for arm in ("control", "A")]
    for path, rate, ttft, peak in zip(paths, (1.05/32, 1/32), (.5, .525), (20000, 21000), strict=True):
        for i in range(2):
            data = path / f"engine-{i}/requests.jsonl"
            records = rows(data)
            for r in records:
                first = r["start"] + ttft
                last = first + rate*127
                r.update(ttft_s=ttft, tpot_s=rate, first=first, last=last, end=last+.001)
            save_rows(data, records)
            hbm = path.parent / f"hbm-{i}.jsonl"
            samples = rows(hbm)
            for r in samples:
                r["hbm_devices"][0]["used_bytes"] = peak
            save_rows(hbm, samples)
    result = gate.comparison(paths, "A", ids, "fake")
    assert result["ratio"] == result["ci_low"] == result["ttft_ratio"] == 1.05
    assert not result["qualified"]
    assert [qualification.performance(result, [20000, peak]) for peak in (20999, 21000, 21001)] == [
        True, True, False
    ]
    for invalid in (dict(identical_outputs=9), dict(identical_warmups=5), dict(token_mismatches=1),
                    dict(replay_verified=False), dict(pairs=9)):
        assert not qualification.performance(dict(result, **invalid), [20000, 21000])
    file = paths[-1] / "result.json"
    save(file, dict(read(file), failed_application_cases=["screening-5"]))
    with pytest.raises(ValueError, match="benchmark rejected"):
        gate.comparison(paths, "A", ids, "fake")


def test_wrong_nonoverlapping_engine_order(dry, tmp_path):
    root = tmp_path / "test"
    shutil.copytree(dry, root)
    ids = read(root / "dry-run.json")["identities"]
    paths = [root / arm / "timing" for arm in ("control", "A")]
    for i, delta in enumerate((100, -100)):
        file = root / "A" / f"hbm-{i}.jsonl"
        save_rows(file, [dict(r, t=r["t"]+delta) for r in rows(file)])
    with pytest.raises(ValueError, match="AB/BA"):
        gate.comparison(paths, "A", ids, "fake")


def test_omitted_case_with_consistent_xml_and_collection(dry, tmp_path):
    root = tmp_path / "A"
    shutil.copytree(dry / "A", root)
    xml, selected = root / "model.xml", root / "model.collection.json"
    gate.junit(xml)
    tree = ET.parse(xml)
    suite = tree.getroot()
    suite.remove(next(c for c in suite if c.get("name") == "test_tool_choice[none]"))
    cases = [n for n in read(selected) if not n.endswith("test_tool_choice[none]")]
    suite.set("tests", str(len(cases)))
    tree.write(xml)
    save(selected, cases)
    with pytest.raises(ValueError, match="model prerequisite"):
        gate.junit(xml)


def test_stale_control_or_changed_reasoning_prerequisite(dry, tmp_path):
    stats = read(dry / "dry-run.json")
    with pytest.raises(ValueError, match="live"):
        gate.review(tmp_path, "A", stats)
    path = tmp_path / "binding.json"
    # Opaque synthetic bytes solely for a change-of-file test.
    expected = gate.binding("A", stats["identities"], dry / "A/SYNTHETIC")
    save(path, expected)
    stale = deepcopy(expected)
    stale["sites"]["control"] = "0"*64
    with pytest.raises(ValueError, match="sites"):
        gate.check_binding(path, stale)
    changed = deepcopy(expected)
    changed["sources"]["tests/inkling_helpers/mini_locks.json"] = "0"*64
    with pytest.raises(ValueError, match="mini_locks"):
        gate.check_binding(path, changed)
    assert audit.inventory()["reviewed_model_cases"] == len(gate.model_cases())
