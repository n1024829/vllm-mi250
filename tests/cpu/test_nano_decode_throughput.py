"""Offline review gates for the Nano decode-throughput controller evidence."""

import json

import pytest

from scripts import nano_decode_throughput as tp
from vllm_cdna2.io import digest, save

REFERENCE = "a" * 64
WHEEL = {"name": "vllm_cdna2-test.whl", "sha256": "b" * 64}
IDENTITY = "c" * 64
TOKENIZER = "d" * 64
INPUTS = "e" * 64
HARDWARE = {
    "device": "AMD Instinct MI210",
    "arch": "gfx90a:sramecc+:xnack-",
    "count": 1,
    "torch": "2.13.0+rocm10.1.0",
    "hip": "6.4",
    "vllm": "0.35.0+rocm10.1.0",
}
COMPILER = {"triton": "3.8.0", "triton_distribution": "3.8.0+git669b31ac.rocm10.1.0"}
CHECKPOINT = {
    "revision": "rev",
    "plan": "plan",
    "reference": REFERENCE,
    "prompts": INPUTS,
    "files": "f" * 64,
}
ERRORS = {"english": 0.01, "french": 0.02, "code": 0.03, "maths": 0.04, "json": 0.05}
PREFIX_ERRORS = {"english": 0.02, "french": 0.01, "code": 0.02, "maths": 0.01, "json": 0.01}
TIMED_METRICS = {
    "off": {
        "decode_tps": [10.0, 11.0, 12.0],
        "ttft": [1.0, 1.1, 1.2],
        "prompt_tps": [100.0, 101.0, 102.0],
        "elapsed": [2.0, 2.1, 2.2],
    },
    "fusion": {
        "decode_tps": [14.0, 15.0, 16.0],
        "ttft": [0.8, 0.9, 1.0],
        "prompt_tps": [120.0, 121.0, 122.0],
        "elapsed": [1.5, 1.6, 1.7],
    },
}


def token_digest(case):
    return digest(["tokens", case])


def fusion_snapshot(*, warmups, captures, replays, calls):
    return {
        "graph_replays": replays,
        "graph_failed": False,
        "fusion": {
            "conv": True,
            "rms": True,
            "expected": {"conv": 32, "rms": 32},
            "warmups": warmups,
            "captures": captures,
            "replays": replays,
            "calls": calls,
            "active": False,
            "failed": False,
        },
    }


def make_arm(arm):
    fusion = arm.startswith("fusion")
    peak = 1000 if fusion else 1100
    clears = []
    state = {"graph_replays": 0, "warmups": 0, "captures": 0, "replays": 0}

    def before():
        if fusion:
            calls = {"conv": 32 if state["warmups"] else 0, "rms": 32 if state["warmups"] else 0}
            if not state["warmups"]:
                calls = {"conv": 0, "rms": 0}
            return fusion_snapshot(
                warmups=state["warmups"],
                captures=state["captures"],
                replays=state["replays"],
                calls=calls,
            )
        return {"graph_replays": state["graph_replays"], "graph_failed": False, "fusion": None}

    def request(case, length, *, trial=None, metrics=None):
        nonlocal state
        old = before()
        if state["graph_replays"] == 0:
            graph_delta = length - 2
        else:
            graph_delta = length - 1
        state["graph_replays"] += graph_delta
        if fusion:
            if state["warmups"] == 0:
                state["warmups"] = 1
                state["captures"] = 1
            else:
                state["captures"] = 1
            state["replays"] += graph_delta
            after_state = fusion_snapshot(
                warmups=state["warmups"],
                captures=state["captures"],
                replays=state["replays"],
                calls={"conv": 32, "rms": 32},
            )
        else:
            after_state = {"graph_replays": state["graph_replays"], "graph_failed": False, "fusion": None}
        record = {
            "case": case,
            "length": length,
            "digest": token_digest(case),
            "finish": "length",
            "dispatch": {"before": old, "after": after_state},
        }
        if trial is not None:
            record["trial"] = trial
            record.update(metrics)
        return record

    short_requests = [request(name, 8) for name in tp.CASES]
    long_passes = []
    for rep in (1, 2):
        requests = [request(name, 64) for name in tp.CASES]
        long_passes.append(
            {
                "pass": rep,
                "cap": 64,
                "errors": dict(ERRORS),
                "prefix_errors": dict(PREFIX_ERRORS),
                "max_error": max(max(ERRORS.values()), max(PREFIX_ERRORS.values())),
                "signature": digest(["long", arm]),
                "digests": {name: token_digest(name) for name in tp.CASES},
                "finishes": dict.fromkeys(tp.CASES, "length"),
                "lengths": dict.fromkeys(tp.CASES, 64),
                "requests": requests,
            }
        )
    short_max = max(ERRORS.values())
    parity = {
        "tokenizer": TOKENIZER,
        "inputs": INPUTS,
        "reference": REFERENCE,
        "short": {
            "cap": 8,
            "errors": dict(ERRORS),
            "max_error": short_max,
            "signature": digest(["short", arm]),
            "digests": {name: token_digest(name) for name in tp.CASES},
            "finishes": dict.fromkeys(tp.CASES, "length"),
            "lengths": dict.fromkeys(tp.CASES, 8),
            "requests": short_requests,
        },
        "long": long_passes,
        "signature": digest(["long", arm]),
        "repeatable": True,
        "clear_count": 15,
        "max_error": max(short_max, long_passes[0]["max_error"]),
    }
    side = "fusion" if fusion else "off"
    timing = {"english": [], "code": []}
    for name in tp.TIMED:
        for index in range(tp.TRIALS):
            metrics = {key: values[index] for key, values in TIMED_METRICS[side].items()}
            timing[name].append(request(name, 64, trial=index, metrics=metrics))
            clears.append(72)
        timing[name] = [
            {
                "trial": record["trial"],
                "digest": record["digest"],
                "length": record["length"],
                "finish": record["finish"],
                **{key: record[key] for key in TIMED_METRICS["off"]},
                "dispatch": record["dispatch"],
            }
            for record in timing[name]
        ]
    timing["clear_count"] = 6
    receipt = None
    if fusion:
        receipt = fusion_snapshot(
            warmups=state["warmups"],
            captures=state["captures"],
            replays=state["replays"],
            calls={"conv": 32, "rms": 32},
        )["fusion"]
    dispatch = {
        "fusion": fusion,
        "expected_calls": tp.expected_calls(arm),
        "requests": 15,
        "trials": 6,
        "graph_replays": state["graph_replays"],
        "receipt": receipt,
    }
    if fusion:
        dispatch.update(
            warmups=receipt["warmups"],
            captures=receipt["captures"],
            replays=receipt["replays"],
            calls=receipt["calls"],
        )
    all_clears = [72] * 15 + clears
    return {
        "arm": arm,
        "stage": "complete",
        "status": "complete",
        "manifest": "1" * 64,
        "identity": IDENTITY,
        "flags": tp.expected_flags(arm),
        "wheel": dict(WHEEL),
        "checkpoint": dict(CHECKPOINT),
        "hardware": dict(HARDWARE),
        "compiler": dict(COMPILER),
        "clears": all_clears,
        "clear_count": 21,
        "peak_bytes": peak,
        "parity": parity,
        "timing": timing,
        "dispatch": dispatch,
    }


def build(root):
    arms = {arm: make_arm(arm) for arm in tp.ARMS}
    write(root, arms)
    return arms


def write(root, arms):
    for arm, row in arms.items():
        save(root / f"{arm}.json", row)


def test_review_accepts_paired_improvement(tmp_path):
    build(tmp_path)
    report = tp.review(tmp_path)
    assert report["action"] == "accept" and report["warnings"] == []
    assert [order["order"] for order in report["orders"]] == [["off-1", "fusion-1"], ["fusion-2", "off-2"]]
    for order in report["orders"]:
        for name in tp.TIMED:
            assert order["prompts"][name]["off"]["decode_tps"] == {
                "median": 11.0,
                "minimum": 10.0,
                "maximum": 12.0,
            }
            assert order["prompts"][name]["fusion"]["decode_tps"] == {
                "median": 15.0,
                "minimum": 14.0,
                "maximum": 16.0,
            }
            assert order["prompts"][name]["delta"]["ttft"] < 0
            assert order["prompts"][name]["speedup"]["decode_tps"] == pytest.approx(15.0 / 11.0)
        assert order["peak_bytes"]["off"] == 1100
        assert order["peak_bytes"]["fusion"] == 1000
        assert order["peak_bytes"]["delta"] == -100
        assert order["peak_bytes"]["ratio"] == pytest.approx(1000 / 1100)
    assert report["summary"]["parity_max_error"] == max(ERRORS.values())
    assert report["summary"]["decode_tps_higher_all_orders_prompts"] is True
    assert "summary" in report


def test_review_order_regression_and_warnings_retain_default(tmp_path):
    arms = build(tmp_path)
    arms["fusion-2"]["timing"]["english"][0]["decode_tps"] = 8.0
    arms["fusion-2"]["timing"]["english"][1]["decode_tps"] = 9.0
    arms["fusion-2"]["timing"]["english"][2]["decode_tps"] = 10.0
    write(tmp_path, arms)
    report = tp.review(tmp_path)
    assert report["action"] == "retain-default"
    assert report["summary"]["decode_tps_higher_all_orders_prompts"] is False


def test_review_regression_warnings_do_not_block_decode_gain(tmp_path):
    arms = build(tmp_path)
    for index in range(3):
        arms["fusion-1"]["timing"]["code"][index]["ttft"] = 2.0
        arms["fusion-1"]["timing"]["code"][index]["elapsed"] = 3.0
        arms["fusion-1"]["timing"]["code"][index]["prompt_tps"] = 50.0
    arms["fusion-2"]["peak_bytes"] = 5000
    write(tmp_path, arms)
    report = tp.review(tmp_path)
    assert report["action"] == "accept"
    assert {warning["metric"] for warning in report["warnings"]} == {
        "ttft",
        "elapsed",
        "prompt_tps",
        "peak_bytes",
    }
    assert report["summary"]["decode_tps_higher_all_orders_prompts"] is True


def test_review_rejects_bad_parity_and_non_repeatable(tmp_path):
    arms = build(tmp_path)
    arms["fusion-1"]["parity"]["short"]["errors"]["english"] = 0.1001
    write(tmp_path, arms)
    with pytest.raises(ValueError, match="bound"):
        tp.review(tmp_path)

    arms = {arm: make_arm(arm) for arm in tp.ARMS}
    arms["off-1"]["parity"]["long"][1]["signature"] = digest(["other"])
    write(tmp_path, arms)
    with pytest.raises(ValueError, match="Non-repeatable"):
        tp.review(tmp_path)


def test_review_rejects_dispatch_tampering(tmp_path):
    arms = build(tmp_path)
    arms["fusion-1"]["timing"]["english"][0]["dispatch"]["after"]["fusion"]["warmups"] = 2
    write(tmp_path, arms)
    with pytest.raises(ValueError, match="Warmup|First|fusion"):
        tp.review(tmp_path)

    arms = build(tmp_path)
    arms["off-1"]["timing"]["code"][2]["dispatch"]["before"]["fusion"] = {
        "conv": False,
        "rms": False,
        "expected": {"conv": 0, "rms": 0},
        "warmups": 0,
        "captures": 0,
        "replays": 0,
        "calls": {"conv": 0, "rms": 0},
        "active": False,
        "failed": False,
    }
    write(tmp_path, arms)
    with pytest.raises(ValueError, match="Off arm"):
        tp.review(tmp_path)

    arms = build(tmp_path)
    arms["fusion-2"]["dispatch"]["calls"] = {"conv": 31, "rms": 32}
    write(tmp_path, arms)
    with pytest.raises(ValueError, match="final fusion|Wrong final"):
        tp.review(tmp_path)


def test_review_rejects_tampered_timed_outputs_and_missing_clears(tmp_path):
    arms = build(tmp_path)
    arms["fusion-2"]["timing"]["code"][1]["digest"] = "0" * 64
    write(tmp_path, arms)
    with pytest.raises(ValueError, match="Unmatched|Timed|drift"):
        tp.review(tmp_path)

    arms = build(tmp_path)
    arms["off-2"]["timing"]["english"][0]["length"] = 63
    write(tmp_path, arms)
    with pytest.raises(ValueError, match="length|Length"):
        tp.review(tmp_path)

    arms = build(tmp_path)
    arms["fusion-1"]["clears"] = arms["fusion-1"]["clears"][:-1]
    write(tmp_path, arms)
    with pytest.raises(ValueError, match="clear"):
        tp.review(tmp_path)


def test_review_rejects_missing_duplicate_and_mismatched_identity(tmp_path):
    arms = build(tmp_path)
    (tmp_path / "off-2.json").unlink()
    with pytest.raises(ValueError, match="Missing arm"):
        tp.review(tmp_path)

    arms = build(tmp_path)
    save(tmp_path / "duplicate.json", arms["off-1"])
    with pytest.raises(ValueError, match="Duplicate arm"):
        tp.review(tmp_path)
    (tmp_path / "duplicate.json").unlink()

    for key, value in (
        ("identity", "9" * 64),
        ("hardware", {**HARDWARE, "device": "AMD Instinct MI250"}),
        ("compiler", {**COMPILER, "triton": "3.7.0"}),
    ):
        arms = build(tmp_path)
        arms["fusion-1"][key] = value
        write(tmp_path, arms)
        with pytest.raises(ValueError, match="Mismatched"):
            tp.review(tmp_path)


def test_review_rejects_wrong_flags_and_incomplete_timing(tmp_path):
    arms = build(tmp_path)
    arms["fusion-1"]["flags"]["VLLM_CDNA2_NANO_GATED_RMS"] = "0"
    write(tmp_path, arms)
    with pytest.raises(ValueError, match="Wrong flags"):
        tp.review(tmp_path)

    arms = build(tmp_path)
    arms["off-1"]["timing"]["english"].pop()
    write(tmp_path, arms)
    with pytest.raises(ValueError, match="Missing timed trials"):
        tp.review(tmp_path)


def test_controller_abba_order_and_failure_stop(tmp_path, monkeypatch):
    from vllm_cdna2.models.mistral5_nano import qualification as q
    from vllm_cdna2.models.mistral5_nano import run_4k

    kit = tmp_path / "kit"
    kit.mkdir()
    wheel_name = "vllm_cdna2-test.whl"
    (kit / wheel_name).write_bytes(b"wheel")
    save(kit / "manifest.json", {"wheel": wheel_name})
    identity = {
        "revision": "rev",
        "plan": "plan",
        "reference": REFERENCE,
        "prompts": INPUTS,
        "files": {"shard": [1, 2, 3]},
    }
    monkeypatch.setattr(run_4k, "verify", lambda *args: None)
    monkeypatch.setattr(q, "inputs", lambda *args, **kwargs: ({}, {}, identity))
    out = tmp_path / "out"
    calls = []

    def launch(arm):
        calls.append(arm)
        summary = json.loads((out / "summary.json").read_text())
        row = make_arm(arm)
        row.update(
            manifest=summary["manifest"],
            identity=summary["identity"],
            wheel=summary["wheel"],
            checkpoint=summary["checkpoint"],
            hardware=HARDWARE,
            compiler=COMPILER,
        )
        save(out / f"{arm}.json", row)

    summary = tp.run("/model", kit, "1" * 64, out, launch=launch)
    assert calls == list(tp.ARMS)
    assert summary["status"] == "complete" and summary["order"] == list(tp.ARMS)
    assert summary["identity"] == digest(identity)
    assert summary["hardware"] == HARDWARE and summary["compiler"] == COMPILER
    assert tp.review(out)["action"] == "accept"

    failed = tmp_path / "failed"

    def stop(arm):
        raise RuntimeError(f"crash {arm}")

    with pytest.raises(RuntimeError, match="crash off-1"):
        tp.run("/model", kit, "1" * 64, failed, launch=stop)
    state = json.loads((failed / "summary.json").read_text())
    assert state["status"] == "failed"
    assert state["attempted_order"] == ["off-1"] and state["order"] == []


def test_arm_environment_preserves_slurm_visibility():
    from vllm_cdna2.models.mistral5_nano import run_4k

    source = {
        "PATH": "/bin",
        "ROCR_VISIBLE_DEVICES": "5",
        "VLLM_CDNA2_NANO_GRAPH_4K": "0",
        "VLLM_CDNA2_NANO_CONV_SILU": "0",
        "VLLM_CDNA2_FUSION": "A",
        "VLLM_CDNA2_OTHER": "keep-out",
    }
    env = tp.arm_environment(source, "fusion-1")
    assert env["ROCR_VISIBLE_DEVICES"] == "5"
    assert env["PATH"] == "/bin"
    for key, value in run_4k.ENV.items():
        if key != "ROCR_VISIBLE_DEVICES":
            assert env[key] == value
    assert env["VLLM_CDNA2_NANO_4K"] == "1"
    assert env["VLLM_CDNA2_NANO_GRAPH_4K"] == "1"
    assert env["VLLM_CDNA2_NANO_PREFILL_4K"] == "0"
    assert env["VLLM_CDNA2_NANO_CONV_SILU"] == "1"
    assert env["VLLM_CDNA2_NANO_GATED_RMS"] == "1"
    assert "VLLM_CDNA2_FUSION" not in env and "VLLM_CDNA2_OTHER" not in env
    absent = tp.arm_environment({"PATH": "/bin"}, "off-2")
    assert absent["ROCR_VISIBLE_DEVICES"] == "0"
    assert absent["VLLM_CDNA2_NANO_CONV_SILU"] == "0"
    assert absent["VLLM_CDNA2_NANO_GATED_RMS"] == "0"
