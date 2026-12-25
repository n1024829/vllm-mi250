"""Offline review and fresh-process controller contracts for full-model MXFP4."""

import json

import pytest

from scripts import nano_mxfp4_compare as cmp
from vllm_cdna2.io import digest, save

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
    "reference": "a" * 64,
    "prompts": "b" * 64,
    "files": "c" * 64,
}
WHEEL = {"name": "vllm_cdna2-test.whl", "sha256": "d" * 64}
ERRORS = dict.fromkeys(cmp.CASES, 0.01)
PREFIX_ERRORS = dict.fromkeys(cmp.CASES, 0.02)


def token_digest(name):
    return digest(["tokens", name])


def prefill_digest(name):
    return digest(["prefill", name])


class ArmState:
    def __init__(self, arm):
        self.arm = arm
        self.modes = cmp.arm_modes(arm)
        self.graph_replays = 0
        self.prefill_count = 0
        self.counters = {"tile16": 0}
        if self.modes["stream"]:
            self.counters["stream"] = 0
        if self.modes["group"]:
            self.counters["sort"] = 0
            self.counters["groups"] = 0
        self.first = True

    def snapshot(self):
        return {
            "graph_replays": self.graph_replays,
            "graph_failed": False,
            "prefill_count": self.prefill_count,
            "expert_dispatch": dict(self.counters),
            "stream_attr": self.modes["stream"],
            "groups_attr": self.modes["group"],
        }

    def request(self, case, kind, length, token_digest_value, finish="length", trial=None, metrics=None):
        before = self.snapshot()
        delta = length - 1
        if self.first:
            self.first = False
            delta += 0 if self.arm.endswith("-1") else 0
        self.graph_replays += delta
        if kind == "prefill":
            self.prefill_count += 32
        if self.modes["stream"] and kind == "decode":
            self.counters["stream"] += 2
        if self.modes["group"] and kind == "prefill":
            self.counters["sort"] += 1
            self.counters["groups"] += 2
        if self.modes["stream"] or self.modes["group"]:
            self.counters["tile16"] += 2 if kind == "prefill" else 0
        else:
            self.counters["tile16"] += 2
        after = self.snapshot()
        record = {
            "case": case,
            "kind": kind,
            "length": length,
            "digest": token_digest_value,
            "finish": finish,
            "dispatch": {"before": before, "after": after},
        }
        if trial is not None:
            record["trial"] = trial
            record.update(metrics)
        return record


def make_arm(arm, *, arm_delta=0.0):
    state = ArmState(arm)
    short_requests = [state.request(name, "decode", 8, token_digest(name)) for name in cmp.CASES]
    long_passes = []
    for rep in (1, 2):
        requests = [state.request(name, "decode", 64, token_digest(name)) for name in cmp.CASES]
        long_passes.append(
            {
                "pass": rep,
                "cap": 64,
                "errors": dict(ERRORS),
                "prefix_errors": dict(PREFIX_ERRORS),
                "max_error": max(max(ERRORS.values()), max(PREFIX_ERRORS.values())),
                "signature": digest(["long"]),
                "digests": {name: token_digest(name) for name in cmp.CASES},
                "finishes": dict.fromkeys(cmp.CASES, "length"),
                "lengths": dict.fromkeys(cmp.CASES, 64),
                "requests": requests,
            }
        )
    prefill = {}
    for name in cmp.TIMED:
        request = state.request(name, "prefill", 8, prefill_digest(name))
        prefill[name] = {
            "digest": prefill_digest(name),
            "finish": "length",
            "length": 8,
            "max_error": 0.01,
            "request": request,
        }
    short_max = max(ERRORS.values())
    long_max = max(max(ERRORS.values()), max(PREFIX_ERRORS.values()))
    parity = {
        "tokenizer": "e" * 64,
        "inputs": "f" * 64,
        "reference": CHECKPOINT["reference"],
        "short": {
            "cap": 8,
            "errors": dict(ERRORS),
            "max_error": short_max,
            "signature": digest(["short", arm]),
            "digests": {name: token_digest(name) for name in cmp.CASES},
            "finishes": dict.fromkeys(cmp.CASES, "length"),
            "lengths": dict.fromkeys(cmp.CASES, 8),
            "requests": short_requests,
        },
        "long": long_passes,
        "prefill": prefill,
        "signature": long_passes[0]["signature"],
        "repeatable": True,
        "clear_count": cmp.PARITY_CLEARS,
        "max_error": max(short_max, long_max, 0.01),
    }
    timing = {
        "decode": {"english": [], "code": [], "clear_count": cmp.TIMING_CLEARS // 2},
        "prefill": {"english": [], "code": [], "clear_count": cmp.TIMING_CLEARS // 2},
    }
    base_tps = {"off": 10.0, "stream": 12.0, "group": 11.0, "both": 13.5}[arm.split("-")[0]]
    for name in cmp.TIMED:
        for index in range(cmp.TRIALS):
            timing["decode"][name].append(
                state.request(
                    name,
                    "decode",
                    64,
                    token_digest(name),
                    trial=index,
                    metrics={
                        "ttft": 1.0 + arm_delta,
                        "prompt_tps": 100.0,
                        "elapsed": 2.0 + arm_delta,
                        "decode_tps": base_tps + index * 0.1,
                    },
                )
            )
    for name in cmp.TIMED:
        for index in range(cmp.TRIALS):
            timing["prefill"][name].append(
                state.request(
                    name,
                    "prefill",
                    8,
                    prefill_digest(name),
                    trial=index,
                    metrics={
                        "ttft": 1.0 + arm_delta,
                        "prompt_tps": 62.0,
                        "elapsed": 1.5 + arm_delta,
                        "decode_tps": base_tps + index * 0.1,
                    },
                )
            )
    return {
        "arm": arm,
        "stage": "complete",
        "status": "complete",
        "manifest": "1" * 64,
        "identity": "2" * 64,
        "flags": cmp.expected_flags(arm),
        "wheel": dict(WHEEL),
        "checkpoint": dict(CHECKPOINT),
        "hardware": dict(HARDWARE),
        "compiler": dict(COMPILER),
        "clears": [72] * cmp.CLEARS,
        "clear_count": cmp.CLEARS,
        "peak_bytes": 1000 + (100 if arm.startswith("off") else 0),
        "parity": parity,
        "timing": timing,
        "dispatch": {
            "stream": state.modes["stream"],
            "group": state.modes["group"],
            "counters": dict(state.counters),
            "stream_attr": state.modes["stream"],
            "groups_attr": state.modes["group"],
            "prefill_count": state.prefill_count,
            "graph_replays": state.graph_replays,
            "requests": cmp.PARITY_CLEARS,
            "trials": 4 * cmp.TRIALS,
        },
        "rollback": {"flags": cmp.expected_flags(arm), "defaults_retained": True},
    }


def write(root, arms):
    for arm, row in arms.items():
        save(root / f"{arm}.json", row)


def build(root):
    arms = {arm: make_arm(arm) for arm in cmp.ARMS}
    write(root, arms)
    return arms


def test_review_accepts_paired_arms_and_reports_orders(tmp_path):
    build(tmp_path)
    report = cmp.review(tmp_path)
    assert report["status"] == "passed" and report["action"] == "paired-evidence-valid"
    assert [order["order"] for order in report["orders"]] == [list(order) for order in cmp.ORDERS]
    assert report["summary"]["rollback"] == "passed"
    assert report["summary"]["defaults_retained"] is True
    stream = report["orders"][0]["candidates"]["stream-1"]["metrics"]["decode-english"]["decode_tps"]
    assert stream["candidate"]["median"] > stream["off"]["median"]
    assert report["summary"]["parity_max_error"] == 0.02


@pytest.mark.parametrize(
    "mutate,match",
    [
        (lambda a: a["stream-1"].update(status="failed"), "Incomplete arm"),
        (lambda a: a["stream-1"]["flags"].update({cmp.STREAM: "0"}), "Wrong flags"),
        (lambda a: a["stream-1"]["parity"]["short"]["errors"].update(english=0.1001), "bound"),
        (lambda a: a["stream-1"]["parity"]["long"][1].update(signature=digest(["other"])), "Non-repeatable"),
        (lambda a: a["stream-1"]["parity"]["prefill"]["english"].update(max_error=0.11), "Prefill parity"),
        (lambda a: a["stream-1"]["timing"]["decode"]["english"].pop(), "Missing timed trials"),
        (lambda a: a["stream-1"]["timing"]["prefill"]["code"][0].update(digest="0" * 64), "drift"),
        (lambda a: a["stream-1"]["dispatch"]["counters"].update(stream=0), "Missing stream"),
        (lambda a: a["group-1"]["dispatch"]["counters"].update(sort=0), "Missing group"),
        (lambda a: a["off-1"]["dispatch"]["counters"].update(bogus=1), "Invalid final counters"),
        (lambda a: a["off-1"]["dispatch"]["counters"].update(stream=1), "Unexpected stream dispatch"),
        (lambda a: a["off-1"]["dispatch"].update(stream=True), "Wrong dispatch mode"),
        (
            lambda a: a["stream-1"]["timing"]["decode"]["english"][0]["dispatch"]["after"].update(
                graph_replays=a["stream-1"]["timing"]["decode"]["english"][0]["dispatch"]["before"][
                    "graph_replays"
                ]
            ),
            "Wrong graph replay",
        ),
        (
            lambda a: a["stream-1"]["timing"]["prefill"]["english"][0]["dispatch"]["after"].update(
                prefill_count=a["stream-1"]["timing"]["prefill"]["english"][0]["dispatch"]["before"][
                    "prefill_count"
                ]
            ),
            "prefill path",
        ),
        (lambda a: a["group-1"].update(rollback={"flags": cmp.expected_flags("group-1")}), "rollback"),
        (lambda a: a["group-1"]["clears"].pop(), "clear"),
        (lambda a: a["both-1"].update(peak_bytes=0), "peak memory"),
    ],
)
def test_review_rejects_tampered_full_model_evidence(tmp_path, mutate, match):
    arms = build(tmp_path)
    mutate(arms)
    write(tmp_path, arms)
    with pytest.raises(ValueError, match=match):
        cmp.review(tmp_path)


def test_review_rejects_missing_duplicate_and_mismatched_identity(tmp_path):
    arms = build(tmp_path)
    (tmp_path / "off-2.json").unlink()
    with pytest.raises(ValueError, match="Missing arm"):
        cmp.review(tmp_path)
    arms = build(tmp_path)
    save(tmp_path / "duplicate.json", arms["off-1"])
    with pytest.raises(ValueError, match="Duplicate arm"):
        cmp.review(tmp_path)
    (tmp_path / "duplicate.json").unlink()
    for key, value in (
        ("identity", "9" * 64),
        ("hardware", {**HARDWARE, "device": "AMD Instinct MI250"}),
        ("compiler", {**COMPILER, "triton": "3.7.0"}),
    ):
        arms = build(tmp_path)
        arms["stream-1"][key] = value
        write(tmp_path, arms)
        with pytest.raises(ValueError, match="Mismatched"):
            cmp.review(tmp_path)


def test_review_rejects_cross_arm_drift_and_rollback_signature(tmp_path):
    arms = build(tmp_path)
    other = digest(["other"])
    arms["off-2"]["parity"]["short"]["digests"]["english"] = other
    arms["off-2"]["parity"]["short"]["requests"][0]["digest"] = other
    write(tmp_path, arms)
    with pytest.raises(ValueError, match="Mismatched short"):
        cmp.review(tmp_path)
    arms = build(tmp_path)
    arms["off-2"]["parity"]["long"][0]["signature"] = digest(["rollback"])
    arms["off-2"]["parity"]["long"][1]["signature"] = digest(["rollback"])
    arms["off-2"]["parity"]["signature"] = digest(["rollback"])
    write(tmp_path, arms)
    with pytest.raises(ValueError, match="Rollback parity drift"):
        cmp.review(tmp_path)


def test_controller_symmetric_order_and_failure_stop(tmp_path, monkeypatch):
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
        "reference": "a" * 64,
        "prompts": "b" * 64,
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

    summary = cmp.run("/model", kit, "1" * 64, out, launch=launch)
    assert calls == list(cmp.ARMS)
    assert summary["status"] == "complete" and summary["order"] == list(cmp.ARMS)
    assert summary["defaults_retained"] is True
    assert cmp.review(out)["status"] == "passed"

    failed = tmp_path / "failed"

    def stop(arm):
        raise RuntimeError(f"crash {arm}")

    with pytest.raises(RuntimeError, match="crash off-1"):
        cmp.run("/model", kit, "1" * 64, failed, launch=stop)
    state = json.loads((failed / "summary.json").read_text())
    assert state["status"] == "failed"
    assert state["attempted_order"] == ["off-1"] and state["order"] == []


def test_arm_environment_clears_and_sets_opt_in_flags():
    from vllm_cdna2.models.mistral5_nano import run_4k

    source = {
        "PATH": "/bin",
        "ROCR_VISIBLE_DEVICES": "5",
        "VLLM_CDNA2_NANO_MXFP4_STREAM": "1",
        "VLLM_CDNA2_NANO_MXFP4_GROUP": "1",
        "VLLM_CDNA2_NANO_CONV_SILU": "0",
        "VLLM_CDNA2_OTHER": "drop",
    }
    env = cmp.arm_environment(source, "both-1")
    assert env["ROCR_VISIBLE_DEVICES"] == "5"
    assert env["PATH"] == "/bin"
    for key, value in run_4k.ENV.items():
        if key != "ROCR_VISIBLE_DEVICES":
            assert env[key] == value
    assert env["VLLM_CDNA2_NANO_4K"] == "1"
    assert env["VLLM_CDNA2_NANO_GRAPH_4K"] == "1"
    assert env["VLLM_CDNA2_NANO_PREFILL_4K"] == "1"
    assert env[cmp.STREAM] == "1" and env[cmp.GROUP] == "1"
    assert "VLLM_CDNA2_OTHER" not in env
    off = cmp.arm_environment({"PATH": "/bin"}, "off-2")
    assert off["ROCR_VISIBLE_DEVICES"] == "0"
    assert off[cmp.STREAM] == "0" and off[cmp.GROUP] == "0"
    stream = cmp.arm_environment({}, "stream-1")
    assert stream[cmp.STREAM] == "1" and stream[cmp.GROUP] == "0"
    group = cmp.arm_environment({}, "group-2")
    assert group[cmp.STREAM] == "0" and group[cmp.GROUP] == "1"
