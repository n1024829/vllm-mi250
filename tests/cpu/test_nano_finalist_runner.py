"""Offline runner, reviewer, tamper and rollback checks for M2.26 C1."""

import copy
import hashlib
from types import SimpleNamespace as NS

import pytest

from vllm_cdna2.io import digest, read, save
from vllm_cdna2.models.mistral5_nano import finalist_model as fm
from vllm_cdna2.models.mistral5_nano import performance, run_4k
from vllm_cdna2.models.mistral5_nano import qualification as q
from vllm_cdna2.models.mistral5_nano import run_finalist_model as runner

COMMON = {
    "manifest": "1" * 64,
    "identity": "a" * 64,
    "tokenizer": "b" * 64,
    "inputs": "c" * 64,
    "wheel": {"name": "vllm_cdna2-test.whl", "sha256": "d" * 64},
    "checkpoint": {
        "revision": "rev",
        "plan": "plan",
        "reference": "e" * 64,
        "prompts": "f" * 64,
        "files": "0" * 64,
    },
    "hardware": {
        "device": "AMD Instinct MI210",
        "arch": "gfx90a:sramecc+:xnack-",
        "count": 1,
        "torch": "2.13.0+rocm10.1.0",
        "hip": "7.16",
        "vllm": "0.35.0+rocm101",
    },
    "compiler": {"triton": "3.8.0", "triton_distribution": "3.8.0+git669b31ac.rocm10.1.0"},
}
PLAN = fm.Plan("c1", 1, fm.WIDE)
ERRORS = {name: 0.01 * (index + 1) for index, name in enumerate(runner.CASES)}
PREFIX_ERRORS = {name: 0.005 * (index + 1) for index, name in enumerate(runner.CASES)}
EVIDENCE = {
    "routes": digest("routes"),
    "attention": digest("attention"),
    "steps": runner.PARITY_STEPS,
    "recurrent": [digest(["state", index]) for index in range(16)],
}
METRICS = {
    "off": {
        "decode_tps": [10.0, 11.0, 12.0],
        "ttft": [1.0, 1.1, 1.2],
        "p95_s": [0.09, 0.091, 0.092],
        "elapsed": [2.0, 2.1, 2.2],
        "batch_tps": [9.0, 9.5, 10.0],
    },
    "c1": {
        "decode_tps": [15.0, 16.0, 17.0],
        "ttft": [0.8, 0.85, 0.9],
        "p95_s": [0.07, 0.072, 0.074],
        "elapsed": [1.5, 1.6, 1.7],
        "batch_tps": [14.0, 14.5, 15.0],
    },
}


def token_digest(name):
    return digest(["tokens", name])


def receipt(steps, calls):
    return {
        "plan": "c1",
        "rows": 1,
        "key": fm.WIDE,
        "expected": {**runner.EXPECTED_CALLS},
        "steps": steps,
        "calls": dict(calls),
        "active": False,
        "failed": False,
    }


def compare_inputs(name="english", cap=runner.DECISIONS):
    tokens = [11 + index for index in range(cap)]
    ref = {
        "tokens": tokens,
        "scores": [-0.25 - 0.01 * index for index in range(cap)],
        "finish": "length",
    }
    row = {"tokens": list(tokens), "scores": list(ref["scores"]), "finish": "length"}
    return name, row, ref


def test_compare_case_accepts_one_valid_case():
    name, row, ref = compare_inputs()
    row["scores"][7] += 0.03
    row["scores"][19] -= 0.07
    assert runner.compare_case(name, row, ref) == pytest.approx(0.07)
    assert runner.compare_case(name, row, ref, cap=runner.DECISIONS) == pytest.approx(0.07)

    name, row, ref = compare_inputs()
    ref["scores"][0] = 0.0
    row["scores"][0] = runner.ATOL
    assert runner.compare_case(name, row, ref) == pytest.approx(runner.ATOL)

    stop_tokens = [11, 12, 2]
    stop_ref = {"tokens": stop_tokens, "scores": [-1.0, -2.0, -3.0], "finish": "stop"}
    stop_row = {"tokens": list(stop_tokens), "scores": [-1.0, -2.0, -3.001], "finish": "stop"}
    assert runner.compare_case("code", stop_row, stop_ref) == pytest.approx(0.001)


def test_compare_case_rejects_greedy_token_and_finish_mismatch():
    name, row, ref = compare_inputs()
    row["tokens"][12] += 1
    with pytest.raises(ValueError, match="Greedy mismatch"):
        runner.compare_case(name, row, ref)

    name, row, ref = compare_inputs()
    row["finish"] = "stop"
    with pytest.raises(ValueError, match="Greedy mismatch"):
        runner.compare_case(name, row, ref)

    name, row, ref = compare_inputs()
    ref["finish"] = "stop"
    with pytest.raises(ValueError, match="Greedy mismatch"):
        runner.compare_case(name, row, ref)


@pytest.mark.parametrize(
    "tokens, finish",
    [
        ([11, 2, 12], "stop"),
        ([11, 12, 13], "length"),
        ([11, 12, 2], "length"),
        ([11, -1], "length"),
        ([11, 262144], "length"),
        ([11, True], "length"),
        ([11] * 65, "length"),
    ],
)
def test_compare_case_rejects_invalid_reference_tokens(tokens, finish):
    name, row, ref = compare_inputs()
    ref.update(tokens=tokens, scores=[-0.1] * len(tokens), finish=finish)
    row.update(tokens=list(tokens), scores=list(ref["scores"]), finish=finish)
    with pytest.raises(ValueError, match="Greedy mismatch"):
        runner.compare_case(name, row, ref)


def test_compare_case_rejects_missing_extra_or_reordered_scores():
    name, row, ref = compare_inputs()
    row["scores"].pop()
    with pytest.raises(ValueError, match="Missing log probabilities"):
        runner.compare_case(name, row, ref)

    name, row, ref = compare_inputs()
    row["scores"].append(0.0)
    with pytest.raises(ValueError, match="Missing log probabilities"):
        runner.compare_case(name, row, ref)

    name, row, ref = compare_inputs()
    ref["scores"].pop()
    with pytest.raises(ValueError, match="Missing log probabilities"):
        runner.compare_case(name, row, ref)

    name, row, ref = compare_inputs()
    ref["scores"].append(0.0)
    with pytest.raises(ValueError, match="Missing log probabilities"):
        runner.compare_case(name, row, ref)

    name, row, ref = compare_inputs()
    row["scores"].reverse()
    with pytest.raises(ValueError, match="Score mismatch"):
        runner.compare_case(name, row, ref)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), runner.ATOL + 0.001])
def test_compare_case_rejects_nonfinite_or_over_limit_scores(value):
    name, row, ref = compare_inputs()
    row["scores"][0] = value
    with pytest.raises(ValueError, match="Score mismatch"):
        runner.compare_case(name, row, ref)


def dispatch_block(arm, selected):
    if arm in runner.PARITY_ARMS:
        labels = [f"short-{name}" for name in runner.CASES]
        labels += [f"long-{rep}-{name}" for rep in (1, 2) for name in runner.CASES]
        labels += ["boundary"]
        lengths = [runner.SHORT_CAP] * len(runner.CASES)
        lengths += [runner.DECISIONS] * (2 * len(runner.CASES))
        lengths += [runner.SHORT_CAP]
    else:
        labels, lengths = [], []
        for name in runner.TIMED:
            labels.append(f"warm-{name}")
            lengths.append(runner.DECISIONS)
            for index in range(runner.TRIALS):
                labels.append(f"trial-{name}-{index}")
                lengths.append(runner.DECISIONS)
    if not selected:
        records = [
            {"label": label, "length": length, "before": None, "after": None}
            for label, length in zip(labels, lengths, strict=True)
        ]
        return records, None
    steps = 0
    calls = dict.fromkeys(fm.KERNELS, 0)
    previous = receipt(steps, calls)
    records = []
    for label, length in zip(labels, lengths, strict=True):
        steps += length - 1
        after = receipt(steps, runner.EXPECTED_CALLS)
        records.append({"label": label, "length": length, "before": previous, "after": after})
        previous = after
    return records, previous


def make_arm(arm, *, common=None, selected_metrics=None):
    common = copy.deepcopy(COMMON if common is None else common)
    selected = runner.selected_arm(arm)
    metrics = METRICS if selected_metrics is None else selected_metrics
    records, final = dispatch_block(arm, selected)
    records, final = copy.deepcopy(records), copy.deepcopy(final)
    parity = arm in runner.PARITY_ARMS
    clear_count = runner.CLEARS["parity" if parity else "timing"]
    row = {
        "arm": arm,
        "name": "c1" if selected else "off",
        "selected": selected,
        "stage": "complete",
        "status": "complete",
        "flags": runner.arm_flags(selected),
        **common,
        "clears": [72] * clear_count,
        "clear_count": clear_count,
        "peak_bytes": 1000 if selected else 1100,
        "dispatch": {
            "selected": selected,
            "requests": records,
            "final": final,
            "clear_count": clear_count,
        },
    }
    if parity:
        short = {
            "cap": runner.SHORT_CAP,
            "errors": dict(ERRORS),
            "max_error": max(ERRORS.values()),
            "signature": digest(["short", arm]),
            "digests": {name: token_digest(name) for name in runner.CASES},
            "finishes": dict.fromkeys(runner.CASES, "length"),
            "lengths": dict.fromkeys(runner.CASES, runner.SHORT_CAP),
        }
        signature = digest(["long", arm])
        passes = [
            {
                "pass": rep,
                "cap": runner.DECISIONS,
                "errors": dict(ERRORS),
                "prefix_errors": dict(PREFIX_ERRORS),
                "max_error": max(max(ERRORS.values()), max(PREFIX_ERRORS.values())),
                "signature": signature,
                "digests": {name: token_digest(name) for name in runner.CASES},
                "finishes": dict.fromkeys(runner.CASES, "length"),
                "lengths": dict.fromkeys(runner.CASES, runner.DECISIONS),
            }
            for rep in (1, 2)
        ]
        row["parity"] = {
            "short": short,
            "long": passes,
            "boundary": {
                "digest": performance.BOUNDARY_OUTPUT,
                "length": runner.SHORT_CAP,
                "finish": "length",
            },
            "signature": signature,
            "repeatable": True,
            "clear_count": clear_count,
            "max_error": max(max(ERRORS.values()), max(PREFIX_ERRORS.values())),
        }
        row["evidence"] = copy.deepcopy(EVIDENCE)
        row["decisions"] = 2 * len(runner.CASES) * runner.DECISIONS
    else:
        side = "c1" if selected else "off"
        warm = {
            name: {
                "digest": token_digest(name),
                "length": runner.DECISIONS,
                "finish": "length",
                "errors": {name: 0.01},
                "max_error": 0.01,
            }
            for name in runner.TIMED
        }
        timing = {}
        for name in runner.TIMED:
            trials = []
            for index in range(runner.TRIALS):
                trial = {
                    "trial": index,
                    "digest": token_digest(name),
                    "length": runner.DECISIONS,
                    "finish": "length",
                }
                trial.update({metric: metrics[side][metric][index] for metric in runner.METRICS})
                trials.append(trial)
            timing[name] = trials
        row["warm"] = warm
        row["timing"] = timing
    return row


def build_evidence(root, *, arms=None, summary_patch=None):
    root.mkdir(parents=True, exist_ok=True)
    arms = arms or {arm: make_arm(arm) for arm in runner.ARMS}
    for arm, row in arms.items():
        save(root / f"{arm}.json", row)
    summary = {
        "status": "complete",
        "plan": {"name": "c1", "rows": 1, "key": fm.WIDE},
        "plan_name": "c1",
        "screen": runner.MODEL_SCREEN,
        "manifest": COMMON["manifest"],
        "identity": COMMON["identity"],
        "wheel": copy.deepcopy(COMMON["wheel"]),
        "checkpoint": copy.deepcopy(COMMON["checkpoint"]),
        "arms": list(runner.ARMS),
        "order": list(runner.ARMS),
        "attempted_order": list(runner.ARMS),
        "hardware": copy.deepcopy(COMMON["hardware"]),
        "compiler": copy.deepcopy(COMMON["compiler"]),
        "rollback": True,
    }
    if summary_patch:
        summary.update(summary_patch)
    save(root / "summary.json", summary)
    return arms


def test_review_accepts_c1_improvement_and_rollback(tmp_path):
    build_evidence(tmp_path)
    report = runner.review(tmp_path)
    assert report["action"] == "accept" and report["warnings"] == []
    assert [order["order"] for order in report["orders"]] == [list(pair) for pair in runner.ORDERS]
    for order in report["orders"]:
        for name in runner.TIMED:
            assert order["prompts"][name]["off"]["decode_tps"] == {
                "median": 11.0,
                "minimum": 10.0,
                "maximum": 12.0,
            }
            assert order["prompts"][name]["c1"]["decode_tps"] == {
                "median": 16.0,
                "minimum": 15.0,
                "maximum": 17.0,
            }
            assert order["prompts"][name]["delta"]["ttft"] < 0
            assert order["prompts"][name]["speedup"]["decode_tps"] == pytest.approx(16.0 / 11.0)
        assert order["peak_bytes"]["off"] == 1100 and order["peak_bytes"]["c1"] == 1000
    assert report["summary"]["parity_max_error"] == max(max(ERRORS.values()), max(PREFIX_ERRORS.values()))
    assert report["summary"]["clears_per_arm"]["parity-off"] == 16
    assert report["summary"]["clears_per_arm"]["off-2"] == 8
    assert report["summary"]["decode_tps_higher_all_orders_prompts"] is True


def test_review_retains_default_on_one_order_regression(tmp_path):
    arms = {arm: make_arm(arm) for arm in runner.ARMS}
    arms["c1-2"]["timing"]["english"][0]["decode_tps"] = 8.0
    arms["c1-2"]["timing"]["english"][1]["decode_tps"] = 9.0
    arms["c1-2"]["timing"]["english"][2]["decode_tps"] = 10.0
    build_evidence(tmp_path, arms=arms)
    report = runner.review(tmp_path)
    assert report["action"] == "retain-default"
    assert report["summary"]["decode_tps_higher_all_orders_prompts"] is False


def test_review_regression_warnings_do_not_block_gain(tmp_path):
    arms = {arm: make_arm(arm) for arm in runner.ARMS}
    for index in range(3):
        arms["c1-1"]["timing"]["code"][index]["ttft"] = 2.0
        arms["c1-1"]["timing"]["code"][index]["p95_s"] = 0.5
        arms["c1-1"]["timing"]["code"][index]["elapsed"] = 3.0
    arms["c1-2"]["peak_bytes"] = 5000
    build_evidence(tmp_path, arms=arms)
    report = runner.review(tmp_path)
    assert report["action"] == "accept"
    assert {warning["metric"] for warning in report["warnings"]} == {
        "ttft",
        "p95_s",
        "elapsed",
        "peak_bytes",
    }


def test_review_rejects_parity_error_and_nonrepeatable(tmp_path):
    arms = {arm: make_arm(arm) for arm in runner.ARMS}
    arms["parity-c1"]["parity"]["short"]["errors"]["english"] = runner.ATOL + 0.001
    build_evidence(tmp_path, arms=arms)
    with pytest.raises(ValueError, match="bound"):
        runner.review(tmp_path)

    arms = {arm: make_arm(arm) for arm in runner.ARMS}
    arms["parity-off"]["parity"]["long"][1]["signature"] = digest("other")
    build_evidence(tmp_path, arms=arms)
    with pytest.raises(ValueError, match="Non-repeatable"):
        runner.review(tmp_path)


def test_review_rejects_route_attention_and_recurrent_tamper(tmp_path):
    for field, value in (
        ("routes", "0" * 64),
        ("attention", "1" * 64),
        ("recurrent", [digest("other")] + [digest(["state", i]) for i in range(1, 16)]),
    ):
        arms = {arm: make_arm(arm) for arm in runner.ARMS}
        arms["parity-c1"]["evidence"][field] = value
        build_evidence(tmp_path, arms=arms)
        with pytest.raises(ValueError, match="drift"):
            runner.review(tmp_path)

    arms = {arm: make_arm(arm) for arm in runner.ARMS}
    arms["parity-c1"]["evidence"]["steps"] -= 1
    build_evidence(tmp_path, arms=arms)
    with pytest.raises(ValueError, match="steps"):
        runner.review(tmp_path)


def test_review_rejects_dispatch_tampering(tmp_path):
    arms = {arm: make_arm(arm) for arm in runner.ARMS}
    arms["c1-1"]["dispatch"]["requests"][0]["after"]["steps"] -= 1
    build_evidence(tmp_path, arms=arms)
    with pytest.raises(ValueError, match="Wrong finalist step delta"):
        runner.review(tmp_path)

    arms = {arm: make_arm(arm) for arm in runner.ARMS}
    arms["off-1"]["dispatch"]["requests"][0]["before"] = receipt(0, dict.fromkeys(fm.KERNELS, 0))
    build_evidence(tmp_path, arms=arms)
    with pytest.raises(ValueError, match="Off arm has dispatch|Off arm has finalist"):
        runner.review(tmp_path)

    arms = {arm: make_arm(arm) for arm in runner.ARMS}
    arms["parity-c1"]["dispatch"]["requests"][0]["after"]["calls"]["w2"] = 27
    build_evidence(tmp_path, arms=arms)
    with pytest.raises(ValueError, match="Wrong finalist calls"):
        runner.review(tmp_path)

    for key, message in (
        ("failed", "failed"),
        ("active", "active"),
        ("plan", "identity"),
        ("key", "identity"),
    ):
        arms = {arm: make_arm(arm) for arm in runner.ARMS}
        if key == "failed":
            arms["c1-2"]["dispatch"]["requests"][-1]["after"]["failed"] = True
        elif key == "active":
            arms["c1-2"]["dispatch"]["requests"][-1]["after"]["active"] = True
        elif key == "plan":
            arms["c1-2"]["dispatch"]["requests"][-1]["after"]["plan"] = "c4"
        else:
            arms["c1-2"]["dispatch"]["requests"][-1]["after"]["key"] = "other"
        build_evidence(tmp_path, arms=arms)
        with pytest.raises(ValueError, match=message):
            runner.review(tmp_path)

    arms = {arm: make_arm(arm) for arm in runner.ARMS}
    arms["parity-c1"]["dispatch"]["final"]["active"] = True
    build_evidence(tmp_path, arms=arms)
    with pytest.raises(ValueError, match="final dispatch"):
        runner.review(tmp_path)

    arms = {arm: make_arm(arm) for arm in runner.ARMS}
    arms["parity-c1"]["dispatch"]["requests"].pop()
    build_evidence(tmp_path, arms=arms)
    with pytest.raises(ValueError, match="dispatch labels"):
        runner.review(tmp_path)


def test_review_rejects_timed_output_and_clear_tampering(tmp_path):
    arms = {arm: make_arm(arm) for arm in runner.ARMS}
    arms["c1-2"]["timing"]["code"][1]["digest"] = "0" * 64
    build_evidence(tmp_path, arms=arms)
    with pytest.raises(ValueError, match="Timed output drift"):
        runner.review(tmp_path)

    arms = {arm: make_arm(arm) for arm in runner.ARMS}
    arms["off-2"]["timing"]["english"][0]["length"] = 63
    build_evidence(tmp_path, arms=arms)
    with pytest.raises(ValueError, match="Wrong timed length"):
        runner.review(tmp_path)

    arms = {arm: make_arm(arm) for arm in runner.ARMS}
    arms["c1-1"]["clears"] = arms["c1-1"]["clears"][:-1]
    build_evidence(tmp_path, arms=arms)
    with pytest.raises(ValueError, match="Wrong cache clears"):
        runner.review(tmp_path)

    arms = {arm: make_arm(arm) for arm in runner.ARMS}
    arms["parity-c1"]["parity"]["boundary"]["digest"] = "0" * 64
    build_evidence(tmp_path, arms=arms)
    with pytest.raises(ValueError, match="4K boundary"):
        runner.review(tmp_path)


def test_review_rejects_identity_flags_summary_and_missing_evidence(tmp_path):
    arms = {arm: make_arm(arm) for arm in runner.ARMS}
    (tmp_path / "off-2.json").parent.mkdir(parents=True, exist_ok=True)
    for arm, row in arms.items():
        save(tmp_path / f"{arm}.json", row)
    summary = {
        "status": "complete",
        "plan": {"name": "c1", "rows": 1, "key": fm.WIDE},
        "plan_name": "c1",
        "screen": runner.MODEL_SCREEN,
        "manifest": COMMON["manifest"],
        "identity": COMMON["identity"],
        "wheel": copy.deepcopy(COMMON["wheel"]),
        "checkpoint": copy.deepcopy(COMMON["checkpoint"]),
        "arms": list(runner.ARMS),
        "order": list(runner.ARMS),
        "attempted_order": list(runner.ARMS),
        "hardware": copy.deepcopy(COMMON["hardware"]),
        "compiler": copy.deepcopy(COMMON["compiler"]),
        "rollback": True,
    }
    save(tmp_path / "summary.json", summary)
    (tmp_path / "off-2.json").unlink()
    with pytest.raises(ValueError, match="Missing arm evidence"):
        runner.review(tmp_path)

    build_evidence(tmp_path)
    save(tmp_path / "duplicate.json", make_arm("off-1"))
    with pytest.raises(ValueError, match="Arm file mismatch"):
        runner.review(tmp_path)
    (tmp_path / "duplicate.json").unlink()

    for key, value in (
        ("identity", "9" * 64),
        ("hardware", {**COMMON["hardware"], "device": "AMD Instinct MI250"}),
        ("compiler", {**COMMON["compiler"], "triton": "3.7.0"}),
    ):
        arms = {arm: make_arm(arm) for arm in runner.ARMS}
        arms["c1-1"][key] = value
        build_evidence(tmp_path, arms=arms)
        with pytest.raises(ValueError, match="Mismatched|MI210|Changed"):
            runner.review(tmp_path)

    arms = {arm: make_arm(arm) for arm in runner.ARMS}
    arms["c1-1"]["flags"]["VLLM_CDNA2_NANO_GRAPH_4K"] = "1"
    build_evidence(tmp_path, arms=arms)
    with pytest.raises(ValueError, match="Wrong flags"):
        runner.review(tmp_path)

    build_evidence(tmp_path, summary_patch={"rollback": False})
    with pytest.raises(ValueError, match="summary"):
        runner.review(tmp_path)

    build_evidence(tmp_path, summary_patch={"order": list(runner.ARMS[:-1])})
    with pytest.raises(ValueError, match="summary"):
        runner.review(tmp_path)


def test_campaign_stops_before_later_arms_on_fault():
    launches = []

    def launch(arm, trace, selected):
        launches.append(arm)
        row = make_arm(arm)
        if arm == "parity-c1":
            row["parity"]["short"]["errors"]["english"] = 1.0
        return row

    with pytest.raises(ValueError, match="bound"):
        runner.campaign(PLAN, launch)
    assert launches == ["parity-off", "parity-c1"]

    launches.clear()
    reports = runner.campaign(PLAN, lambda arm, trace, selected: (launches.append(arm) or make_arm(arm)))
    assert launches == list(runner.ARMS)
    assert list(reports) == list(runner.ARMS)


def test_arm_environment_preserves_slurm_visibility():
    source = {
        "PATH": "/bin",
        "ROCR_VISIBLE_DEVICES": "5",
        "VLLM_CDNA2_NANO_GRAPH_4K": "1",
        "VLLM_CDNA2_NANO_CONV_SILU": "1",
        "VLLM_CDNA2_FUSION": "on",
        "VLLM_CDNA2_OTHER": "remove",
    }
    env = runner.arm_environment(source, True)
    assert env["ROCR_VISIBLE_DEVICES"] == "5" and env["PATH"] == "/bin"
    for key, value in run_4k.ENV.items():
        if key != "ROCR_VISIBLE_DEVICES":
            assert env[key] == value
    assert env["VLLM_CDNA2_NANO_GRAPH_4K"] == "0"
    assert env["VLLM_CDNA2_NANO_PREFILL_4K"] == "0"
    assert env["VLLM_CDNA2_NANO_FINALIST"] == "c1"
    assert env["VLLM_CDNA2_NANO_CONV_SILU"] == "0"
    assert "VLLM_CDNA2_FUSION" not in env and "VLLM_CDNA2_OTHER" not in env
    assert "VLLM_CDNA2_NANO_SINGLE" not in env
    off = runner.arm_environment({"PATH": "/bin"}, False)
    assert off["ROCR_VISIBLE_DEVICES"] == "0"
    assert off["VLLM_CDNA2_NANO_FINALIST"] == "off"


def test_run_controller_summary_review_and_failure(tmp_path, monkeypatch):
    kit = tmp_path / "kit"
    kit.mkdir()
    wheel_name = "vllm_cdna2-test.whl"
    (kit / wheel_name).write_bytes(b"wheel")
    save(kit / "manifest.json", {"wheel": wheel_name})
    identity = {
        "revision": "rev",
        "plan": "plan",
        "reference": performance.REFERENCE_SHA256,
        "prompts": "f" * 64,
        "files": {"shard": [1, 2, 3]},
    }
    reference = {
        name: {
            "tokens": [index] * runner.DECISIONS,
            "scores": [0.0] * runner.DECISIONS,
            "finish": "length",
        }
        for index, name in enumerate(runner.CASES, 1)
    }
    monkeypatch.setattr(runner, "admission", lambda name, report: PLAN)
    monkeypatch.setattr(run_4k, "verify", lambda *args: None)
    monkeypatch.setattr(q, "inputs", lambda *args, **kwargs: ({}, reference, identity))
    out = tmp_path / "out"
    calls = []

    def launch(arm):
        calls.append(arm)
        summary = read(out / "summary.json")
        common = {
            "manifest": summary["manifest"],
            "identity": summary["identity"],
            "tokenizer": COMMON["tokenizer"],
            "inputs": COMMON["inputs"],
            "wheel": summary["wheel"],
            "checkpoint": summary["checkpoint"],
            "hardware": copy.deepcopy(COMMON["hardware"]),
            "compiler": copy.deepcopy(COMMON["compiler"]),
        }
        save(out / f"{arm}.json", make_arm(arm, common=common))

    summary = runner.run("c1", {}, "/model", kit, "1" * 64, out, launch=launch)
    assert calls == list(runner.ARMS)
    assert summary["status"] == "complete" and summary["rollback"] is True
    assert summary["order"] == list(runner.ARMS)
    assert runner.review(out)["action"] == "accept"

    failed = tmp_path / "failed"

    def stop(arm):
        if arm == "c1-1":
            raise RuntimeError("crash c1-1")
        summary = read(failed / "summary.json")
        common = {
            "manifest": summary["manifest"],
            "identity": summary["identity"],
            "tokenizer": COMMON["tokenizer"],
            "inputs": COMMON["inputs"],
            "wheel": summary["wheel"],
            "checkpoint": summary["checkpoint"],
            "hardware": copy.deepcopy(COMMON["hardware"]),
            "compiler": copy.deepcopy(COMMON["compiler"]),
        }
        save(failed / f"{arm}.json", make_arm(arm, common=common))

    with pytest.raises(RuntimeError, match="crash c1-1"):
        runner.run("c1", {}, "/model", kit, "1" * 64, failed, launch=stop)
    state = read(failed / "summary.json")
    assert state["status"] == "failed"
    assert state["attempted_order"] == ["parity-off", "parity-c1", "off-1", "c1-1"]
    assert state["order"] == ["parity-off", "parity-c1", "off-1"]
    with pytest.raises(ValueError, match="new"):
        runner.run("c1", {}, "/model", kit, "1" * 64, out, launch=launch)


def test_cli_rejects_c4_before_reading_screen():
    for name in runner.fm.C4_PLANS:
        with pytest.raises(ValueError, match="#69"):
            runner.main([name, "missing-report.json", "check"])


class FakeTensor:
    def __init__(self, shape, values):
        self.shape = tuple(shape)
        self.values = list(values)

    def detach(self):
        return self

    def clone(self):
        return FakeTensor(self.shape, self.values)

    def to(self, *args, **kwargs):
        return self

    def contiguous(self):
        return self

    def tolist(self):
        return list(self.values)

    def view(self, dtype):
        return self

    def numpy(self):
        return NS(tobytes=lambda: bytes(self.values))

    def __getitem__(self, index):
        if len(self.shape) == 2:
            return FakeTensor(self.shape[1:], self.values)
        raise TypeError("Scalar fake tensor has no rows")


def fake_evidence():
    evidence = object.__new__(runner.Evidence)
    evidence.torch = NS(int32=object(), uint8=object(), Tensor=FakeTensor)
    evidence.route_hash = hashlib.sha256()
    evidence.attention_hash = hashlib.sha256()
    evidence.steps = 0
    evidence.used = {}
    evidence._routes = []
    evidence._attention = []
    evidence._prefill = False
    evidence._decode = False
    evidence.original_project = lambda *args, **kwargs: "projected"
    evidence.original_attend = lambda pages, *args, **kwargs: pages.select("m", "q", "c")
    evidence.original_gdp = lambda *args, **kwargs: "gdp"
    return evidence


def route_project(evidence):
    packed = FakeTensor((1, 10), range(10))
    return evidence.project(None, None, None, packed, None, "packed", repeat=10)


def attend_once(evidence, prefilling):
    ids = FakeTensor((10,), range(10))
    pages = NS(select=lambda m, queries, coeff: ids)
    batch = NS(is_prefilling=NS(any=lambda: NS(item=lambda: prefilling)))
    return evidence.attend(pages, batch, None, None, None, None, None)


def gdp_meta(prefills, decodes):
    return NS(
        num_prefills=prefills,
        num_decodes=decodes,
        non_spec_state_indices_tensor=None,
    )


@pytest.mark.parametrize("source", ["attend", "gdp"])
def test_evidence_skips_prefill_routes_without_attention(source):
    evidence = fake_evidence()
    route_digest = evidence.route_hash.hexdigest()
    attention_digest = evidence.attention_hash.hexdigest()

    def body():
        for _ in range(28 * 6):
            assert route_project(evidence) == "projected"
        if source == "gdp":
            for _ in range(32):
                assert evidence.gdp(None, None, None, None, gdp_meta(1, 0)) == "gdp"
        else:
            for _ in range(8):
                attend_once(evidence, True)
        return "prefill"

    assert evidence.step(body) == "prefill"
    assert evidence.steps == 0
    assert evidence.route_hash.hexdigest() == route_digest
    assert evidence.attention_hash.hexdigest() == attention_digest


def test_evidence_ignores_async_empty_step():
    evidence = fake_evidence()
    before = evidence.route_hash.hexdigest(), evidence.attention_hash.hexdigest()
    assert evidence.step(lambda: []) == []
    assert evidence.steps == 0
    assert (evidence.route_hash.hexdigest(), evidence.attention_hash.hexdigest()) == before


@pytest.mark.parametrize("routes,attention", [(0, 0), (1, 0), (27, 8), (28, 7), (27, 1)])
def test_evidence_rejects_partial_decode(routes, attention):
    evidence = fake_evidence()
    before = evidence.route_hash.hexdigest(), evidence.attention_hash.hexdigest()

    def body():
        assert evidence.gdp(None, None, None, None, gdp_meta(0, 1)) == "gdp"
        for _ in range(routes):
            route_project(evidence)
        for _ in range(attention):
            attend_once(evidence, False)
        return "decode"

    with pytest.raises(ValueError, match="Incomplete finalist evidence step"):
        evidence.step(body)
    assert evidence.steps == 0
    assert (evidence.route_hash.hexdigest(), evidence.attention_hash.hexdigest()) == before


def test_evidence_hashes_full_decode_step():
    evidence = fake_evidence()
    before = evidence.route_hash.hexdigest(), evidence.attention_hash.hexdigest()

    def body():
        assert evidence.gdp(None, None, None, None, gdp_meta(0, 1)) == "gdp"
        for _ in range(28):
            route_project(evidence)
        for _ in range(8):
            attend_once(evidence, False)
        return "decode"

    assert evidence.step(body) == "decode"
    assert evidence.steps == 1
    first = evidence.route_hash.hexdigest(), evidence.attention_hash.hexdigest()
    assert all(a != b for a, b in zip(first, before, strict=True))
    assert evidence.step(body) == "decode"
    assert evidence.steps == 2
    second = evidence.route_hash.hexdigest(), evidence.attention_hash.hexdigest()
    assert all(a != b for a, b in zip(second, first, strict=True))


class FakeTimedEngine:
    def __init__(self, batches):
        self.batches = [list(batch) for batch in batches]
        self.added = []

    def add_request(self, request_id, prompt, params):
        self.added.append((request_id, prompt, params))

    def has_unfinished_requests(self):
        return bool(self.batches)

    def step(self):
        return self.batches.pop(0)


def timed_row(
    tag,
    prompt,
    tokens,
    *,
    finished=False,
    finish_reason=None,
    request_id=None,
    outputs=None,
):
    output = NS(token_ids=list(tokens), finish_reason=finish_reason)
    return NS(
        request_id=tag if request_id is None else request_id,
        prompt_token_ids=list(prompt),
        outputs=[output] if outputs is None else outputs,
        finished=finished,
    )


def timed_clock(*, start=100.0, step=0.25):
    value = start

    def now():
        nonlocal value
        current = value
        value += step
        return current

    return now


def patch_timed_clock(monkeypatch, clock=None):
    monkeypatch.setattr(runner.worker, "sampling", lambda cap, **kwargs: NS(cap=cap, **kwargs))
    monkeypatch.setattr(runner.time, "perf_counter", timed_clock() if clock is None else clock)


def timed_case(name="english"):
    prompt = runner.nf.CASES[name][1]
    tokens = [11 + index for index in range(runner.DECISIONS)]
    expected = {name: {"tokens": tokens, "finish": "length"}}
    return name, prompt, tokens, expected


def test_timed_tolerates_empty_async_batches(monkeypatch):
    name, prompt, tokens, expected = timed_case()
    tag = "trial-english-0"
    batches = [
        [],
        [timed_row(tag, prompt, tokens[:7])],
        [],
        [],
        [timed_row(tag, prompt, tokens[:19])],
        [timed_row(tag, prompt, tokens, finished=True, finish_reason="length")],
    ]
    engine = FakeTimedEngine(batches)
    patch_timed_clock(monkeypatch)
    result = runner.timed(engine, name, expected, tag, lambda: None)
    assert engine.added[0][0] == tag
    assert engine.added[0][1] == {"prompt_token_ids": prompt}
    assert result["digest"] == digest(tokens)
    assert result["length"] == runner.DECISIONS
    assert result["finish"] == "length"
    assert result["ttft"] == pytest.approx(0.25)
    assert result["elapsed"] == pytest.approx(1.0)
    assert result["decode_tps"] == pytest.approx(126.0)


@pytest.mark.parametrize(
    "kind",
    ["wrong-request", "multiple-rows", "empty-outputs", "multiple-outputs"],
)
def test_timed_rejects_unmatched_or_invalid_batches(monkeypatch, kind):
    name, prompt, tokens, expected = timed_case()
    tag = "trial-english-0"
    row = timed_row(tag, prompt, tokens[:4])
    if kind == "wrong-request":
        batches = [[timed_row(tag, prompt, tokens[:4], request_id="other")]]
    elif kind == "multiple-rows":
        batches = [[row, timed_row(tag, prompt, tokens[:4])]]
    elif kind == "empty-outputs":
        batches = [[timed_row(tag, prompt, tokens[:4], outputs=[])]]
    else:
        output = NS(token_ids=list(tokens[:4]), finish_reason=None)
        batches = [[timed_row(tag, prompt, tokens[:4], outputs=[output, output])]]
    engine = FakeTimedEngine(batches)
    patch_timed_clock(monkeypatch)
    with pytest.raises(ValueError, match="Incomplete timed batch"):
        runner.timed(engine, name, expected, tag, lambda: None)


@pytest.mark.parametrize(
    "kind,message",
    [
        ("prompt", "Changed timed prompt"),
        ("prefix", "Changed timed prefix"),
        ("output", "Timed output drift"),
        ("missing-finish", "Missing timed finish"),
    ],
)
def test_timed_rejects_prompt_prefix_output_and_finish_drift(monkeypatch, kind, message):
    name, prompt, tokens, expected = timed_case()
    tag = "trial-english-0"
    if kind == "prompt":
        batches = [[timed_row(tag, prompt[:-1], tokens[:4])]]
    elif kind == "prefix":
        first = timed_row(tag, prompt, tokens[:7])
        drifted = tokens[:7].copy()
        drifted[3] += 100
        batches = [[first], [timed_row(tag, prompt, drifted)]]
    elif kind == "output":
        drifted = tokens[:-1] + [tokens[-1] + 1]
        batches = [[timed_row(tag, prompt, drifted, finished=True, finish_reason="length")]]
    else:
        batches = [[timed_row(tag, prompt, tokens, finished=False)]]
    engine = FakeTimedEngine(batches)
    patch_timed_clock(monkeypatch)
    with pytest.raises(ValueError, match=message):
        runner.timed(engine, name, expected, tag, lambda: None)


def test_timed_rejects_invalid_samples(monkeypatch):
    name, prompt, tokens, expected = timed_case()
    tag = "trial-english-0"
    batches = [[timed_row(tag, prompt, tokens, finished=True, finish_reason="length")]]
    engine = FakeTimedEngine(batches)
    patch_timed_clock(monkeypatch, lambda: 100.0)
    with pytest.raises(ValueError, match="Invalid timed samples"):
        runner.timed(engine, name, expected, tag, lambda: None)


def test_generate_tolerates_empty_async_batches(monkeypatch):
    name, prompt, _, _ = timed_case()
    tokens = [11, 12, 13, 14]
    rows = []
    for length, finished in ((2, False), (4, True)):
        ids = tokens[:length]
        logprobs = [
            {
                token: NS(logprob=-0.1 * (index + 1)),
                token + 100: NS(logprob=-1.0 - index),
            }
            for index, token in enumerate(ids)
        ]
        output = NS(token_ids=ids, logprobs=logprobs, finish_reason="length" if finished else None)
        rows.append(
            NS(
                request_id=f"short-{name}",
                prompt_token_ids=list(prompt),
                outputs=[output],
                finished=finished,
            )
        )
    engine = FakeTimedEngine([[], [rows[0]], [], [rows[1]]])
    monkeypatch.setattr(runner.time, "perf_counter", timed_clock())
    result = runner.nf.generate(engine, prompt, f"short-{name}", object(), cap=len(tokens))
    assert result["tokens"] == tokens
    assert result["scores"] == pytest.approx([-0.1, -0.2, -0.3, -0.4])
    assert result["finish"] == "length"
    assert result["top_two"][0][0][1] == pytest.approx(-0.1)


def test_module_imports_no_device_stack():
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from vllm_cdna2.models.mistral5_nano import run_finalist_model, "
            "finalist_model; assert not {'torch', 'triton', 'vllm'}.intersection(sys.modules)",
        ],
        check=True,
    )
