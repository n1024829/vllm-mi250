"""Offline component qualification evidence and fail-closed review contracts."""

import copy
import json
import statistics

import pytest

from scripts import nano_mxfp4_compare as compare
from scripts import nano_mxfp4_qualify as qualify

COMMIT = "a" * 40
DIGEST = "b" * 64
WHEEL = {"name": "vllm_cdna2-0.2.0-py3-none-any.whl", "sha256": "c" * 64}
IDENTITY = {
    "job": "12345",
    "partition": "MI210",
    "commit": COMMIT,
    "sif_sha256": "d" * 64,
    "wheel": WHEEL,
}
DEVICE = {
    "name": "AMD Instinct MI210",
    "arch": "gfx90a:sramecc+:xnack-",
    "supported": True,
}
SAMPLES = [1.0, 2.0, 3.0, 4.0, 5.0]
COUNT = qualify.WARM + qualify.TRIALS


def sample(values):
    return {
        "samples_ms": list(values),
        "median_ms": statistics.median(values),
        "range_ms": [min(values), max(values)],
    }


def dispatch(rows, stream, groups, count):
    return qualify.expected_dispatch(rows, stream, groups, count)


def stream_timing(order, on_ratio=0.9):
    return {
        "workload": "block",
        "order": order,
        "off": sample(SAMPLES),
        "stream": sample([v * on_ratio for v in SAMPLES]),
        "dispatch": {
            "off": {"tile16": 2 * COUNT},
            "on": {"stream": 2 * COUNT},
        },
    }


def group_timing(order, rows, on_ratio=0.9):
    return {
        "order": order,
        "off": sample(SAMPLES),
        "on": sample([v * on_ratio for v in SAMPLES]),
        "dispatch": {
            "off": {"tile16": 2 * COUNT},
            "on": dispatch(rows, False, True, COUNT),
        },
    }


def make_result():
    stream = {
        "rows": 1,
        "parity": {
            "off_on_off": [{"tile16": 2}, {"stream": 2}, {"tile16": 2}],
            "exact": True,
            "nonmutation": True,
        },
        "changed_restored_routes": {
            "changed_differs": True,
            "changed_exact": True,
            "restored_equal": True,
            "nonmutation": True,
            "dispatch": {
                "changed_off": {"tile16": 2},
                "changed_on": {"stream": 2},
                "restored_off": {"tile16": 2},
                "restored_on": {"stream": 2},
            },
        },
        "fallback": {"k": 96, "rows": 1, "dispatch": [{"tile16": 2}] * 3, "exact": True},
        "timings": [stream_timing("01"), stream_timing("10")],
        "peak_bytes": 1000,
        "scratch_bytes": 10000,
    }
    cases = []
    for rows in qualify.ROWS:
        for pattern in qualify.PATTERNS:
            on_dispatch = dispatch(rows, False, True, 1)
            routing_bytes = rows * 10 * 12
            cases.append(
                {
                    "rows": rows,
                    "pattern": pattern,
                    "matches": {"slots": rows * 10, "distinct": 10, "max_run": rows},
                    "parity": {
                        "off_on_off": [{"tile16": 2}, on_dispatch, {"tile16": 2}],
                        "exact": True,
                        "nonmutation": True,
                    },
                    "changed_restored_routes": {
                        "changed_differs": True,
                        "changed_exact": True,
                        "restored_equal": True,
                        "nonmutation": True,
                        "dispatch": {
                            "changed_off": {"tile16": 2},
                            "changed_on": on_dispatch,
                            "restored_off": {"tile16": 2},
                            "restored_on": on_dispatch,
                        },
                    },
                    "sort_count": 1 if rows > 1 else 0,
                    "routing_bytes": routing_bytes,
                    "scratch_bytes": 100000 + routing_bytes,
                    "peak_bytes": 2000 + rows,
                    "timings": [
                        group_timing("01", rows),
                        group_timing("10", rows),
                    ],
                }
            )
    prefill = []
    for rows in qualify.PREFILL_ROWS:
        bm = 32 if rows >= 256 else 16
        stats = {
            "mismatch_words": 1,
            "total_words": rows * 10 * 16,
            "first_mismatch_index": 0,
            "max_abs_error": 0.001,
            "nonfinite_mismatch": 0,
        }
        prefill.append(
            {
                "rows": rows,
                "pattern": "recorded",
                "bm": bm,
                "path": "prefill",
                "dispatch": {"tile16": 2},
                "routing_bytes": 1000 + rows,
                "common_scratch_bytes": 100000,
                "ordered_scratch_bytes": 100000,
                "w1": dict(stats),
                "w2": dict(stats),
                "combined": dict(stats),
                "production_candidate": False,
                "wrapper_removed": True,
                "ordered_preserved": True,
            }
        )
    return {
        "status": "complete",
        "scope": "synthetic component only",
        "identity": copy.deepcopy(IDENTITY),
        "site_sha256": DIGEST,
        "device": copy.deepcopy(DEVICE),
        "torch": "2.13.0+rocm10.1.0",
        "hip": "7.16.26385",
        "decode": {
            "all_e2m1_codes": True,
            "codes_checked": 16,
            "scale_codes_checked": 256,
            "subnormal_scale_codes": [0, 1, 2],
            "subnormal_words": 237,
            "nan_code_255": True,
            "tail_k": 160,
            "tail_words": 16 * 160,
            "bk32_vs_bk128_mismatch_words": 0,
            "cpu_mismatch_words": 0,
            "w1_shape": [4096, 768],
            "w2_shape": [768, 4096],
            "w1_full_mismatch_words": 0,
            "w2_full_mismatch_words": 0,
        },
        "stream": stream,
        "groups": {"cases": cases, "peak_bytes": 3000},
        "grouped_prefill": {
            "rows": [record["rows"] for record in prefill],
            "records": prefill,
            "production_candidate": False,
            "wrapper_removed": True,
            "ordered_preserved": True,
            "decision": "rejected-for-production",
            "peak_bytes": 5000,
        },
        "rollback": {
            "status": "passed",
            "flags": {qualify.STREAM: "0", qualify.GROUP: "0"},
            "defaults_retained": True,
            "ordered_dispatch": [{"tile16": 2}] * 3,
            "exact": True,
        },
    }


def write(root, result, *, events=True):
    (root / "result.json").write_text(json.dumps(result, allow_nan=False))
    if events:
        lines = [{"event": "start"}, {"event": "complete", "status": "complete"}]
        (root / "events.jsonl").write_text("\n".join(json.dumps(line) for line in lines) + "\n")


def test_review_accepts_complete_component_evidence(tmp_path):
    result = make_result()
    write(tmp_path, result)
    report = qualify.review(tmp_path)
    assert report["status"] == "passed" and report["action"] == "component-evidence-valid"
    assert report["summary"]["group_cases"] == len(qualify.ROWS) * len(qualify.PATTERNS)
    assert report["summary"]["prefill_rows"] == list(qualify.PREFILL_ROWS)
    assert report["summary"]["defaults_retained"] is True
    assert len(report["summary"]["crossover"]) == len(qualify.ROWS) * len(qualify.PATTERNS)


@pytest.mark.parametrize(
    "mutate,match",
    [
        (lambda r: r.update(status="failed"), "incomplete"),
        (lambda r: r["identity"].update(partition="MI250"), "MI210"),
        (lambda r: r["identity"].update(commit="abc"), "commit"),
        (lambda r: r["identity"]["wheel"].update(sha256="abc"), "wheel"),
        (lambda r: r.update(site_sha256="abc"), "site identity"),
        (lambda r: r["device"].update(name="AMD Instinct MI250"), "MI210"),
        (lambda r: r["decode"].update(bk32_vs_bk128_mismatch_words=1), "Decode mismatch"),
        (lambda r: r["decode"].update(subnormal_scale_codes=[0]), "subnormal"),
        (lambda r: r["decode"].update(w1_shape=[768, 4096]), "Wrong shapes"),
        (lambda r: r["stream"]["parity"].update(off_on_off=[{"tile16": 2}]), "parity dispatch"),
        (lambda r: r["stream"]["parity"].update(exact=False), "parity failed"),
        (lambda r: r["stream"]["changed_restored_routes"].update(restored_equal=False), "rollback"),
        (lambda r: r["stream"]["fallback"].update(dispatch=[{"stream": 2}]), "fallback"),
        (lambda r: r["stream"]["timings"][0]["off"]["samples_ms"].pop(), "samples"),
        (lambda r: r["stream"]["timings"][0]["stream"].update(median_ms=999.0), "median"),
        (lambda r: r["stream"]["timings"][0].update(dispatch={"off": {"tile16": 2}, "on": {}}), "dispatch"),
        (lambda r: r["stream"].update(peak_bytes=0), "peak memory"),
        (lambda r: r["groups"]["cases"].pop(), "sweep"),
        (lambda r: r["groups"]["cases"][0].update(sort_count=1), "sort count"),
        (lambda r: r["groups"]["cases"][0]["parity"].update(exact=False), "parity failed"),
        (lambda r: r["groups"]["cases"][1]["timings"][0]["on"].update(range_ms=[0, 1]), "range"),
        (lambda r: r["groups"]["cases"][1].update(scratch_bytes=10), "scratch"),
        (lambda r: r["grouped_prefill"].update(production_candidate=True), "rejected"),
        (lambda r: r["grouped_prefill"].update(wrapper_removed=False), "wrapper"),
        (lambda r: r["grouped_prefill"]["records"][0].update(bm=32), "scratch"),
        (lambda r: r["grouped_prefill"]["records"][0]["combined"].update(mismatch_words=-1), "stats"),
        (lambda r: r["grouped_prefill"]["records"][0]["combined"].update(first_mismatch_index=None), "stats"),
        (lambda r: r["rollback"].update(defaults_retained=False), "Defaults"),
        (lambda r: r["rollback"].update(flags={qualify.STREAM: "1", qualify.GROUP: "0"}), "restored"),
        (lambda r: r["rollback"].update(ordered_dispatch=[{"stream": 2}] * 3), "dispatch changed"),
        (lambda r: r["stream"].update(scratch_bytes=0), "scratch"),
    ],
)
def test_review_rejects_tampered_component_evidence(tmp_path, mutate, match):
    result = make_result()
    mutate(result)
    write(tmp_path, result)
    with pytest.raises(ValueError, match=match):
        qualify.review(tmp_path)


def test_review_requires_events_and_valid_json(tmp_path):
    result = make_result()
    write(tmp_path, result, events=False)
    with pytest.raises(ValueError, match="events"):
        qualify.review(tmp_path)
    write(tmp_path, result)
    (tmp_path / "events.jsonl").write_text("{bad json}\n")
    with pytest.raises(ValueError, match="Malformed event"):
        qualify.review(tmp_path)
    (tmp_path / "result.json").write_text("{bad json}\n")
    with pytest.raises(ValueError, match="Malformed component"):
        qualify.review(tmp_path)
    (tmp_path / "result.json").unlink()
    with pytest.raises(ValueError, match="result"):
        qualify.review(tmp_path)
    with pytest.raises(ValueError, match="directory"):
        qualify.review(tmp_path / "missing")


def test_component_gate_selects_timing_winners(tmp_path):
    result = make_result()
    write(tmp_path, result)
    gate = compare.component_gate(tmp_path)
    assert gate["stream"] is True and gate["group"] is True
    assert gate["retained"] == ["stream", "group"]

    slow = copy.deepcopy(result)
    for entry in slow["stream"]["timings"]:
        entry["stream"]["samples_ms"] = [v * 2 for v in SAMPLES]
        entry["stream"]["median_ms"] = statistics.median(entry["stream"]["samples_ms"])
        entry["stream"]["range_ms"] = [min(entry["stream"]["samples_ms"]), max(entry["stream"]["samples_ms"])]
    for case in slow["groups"]["cases"]:
        for entry in case["timings"]:
            entry["on"]["samples_ms"] = [v * 2 for v in SAMPLES]
            entry["on"]["median_ms"] = statistics.median(entry["on"]["samples_ms"])
            entry["on"]["range_ms"] = [min(entry["on"]["samples_ms"]), max(entry["on"]["samples_ms"])]
    slow_dir = tmp_path / "slow"
    slow_dir.mkdir()
    write(slow_dir, slow)
    qualify.review(slow_dir)
    with pytest.raises(ValueError, match="skip full-model"):
        compare.component_gate(slow_dir)
