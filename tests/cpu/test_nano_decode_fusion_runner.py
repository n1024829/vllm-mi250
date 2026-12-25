"""Config-list campaigns, generalized review, profile and state evidence gates."""

import hashlib
import json

import pytest

from scripts import nano_decode_throughput as tp
from vllm_cdna2.io import digest, save
from vllm_cdna2.models.mistral5_nano.nano_evidence import routes_digest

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
    "hip": "7.16",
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
TIMED = ("english", "code")
CONFIGS = ("off", "conv", "rms", "both", "stack", "router", "writer")


def token_digest(case):
    return digest(["tokens", case])


def metrics(config, trial):
    base = ("english", "code")
    if config == "off":
        factor = 1.0
    else:
        factor = 1.2
    return {
        "decode_tps": (10.0 if base[trial % 2] == "english" else 10.0) * factor + trial * 0.01,
        "ttft": 1.0,
        "prompt_tps": 100.0,
        "elapsed": 2.0 / factor - trial * 0.001,
    }


def receipt(config, kind, graph_replays, *, warmed=True):
    if kind == "fusion":
        flags = {"conv": config in ("conv", "both"), "rms": config in ("rms", "both")}
        expected = tp.expected_calls("off-1", config=config, new_mode=True)
        calls_names = ("conv", "rms")
    else:
        flags = {name: config == name for name in tp.EXPERIMENT_KERNELS}
        expected = tp.expected_experiment_calls("off-1", config=config, new_mode=True)
        calls_names = tp.EXPERIMENT_KERNELS
    if not any(flags.values()):
        return None
    calls = expected if warmed else {name: 0 for name in calls_names}
    value = {
        **flags,
        "expected": expected,
        "warmups": 1 if warmed else 0,
        "captures": 1 if warmed else 0,
        "replays": graph_replays if warmed else 0,
        "calls": calls,
        "active": False,
        "failed": False,
    }
    if kind == "experiment":
        resources = {}
        if flags.get("stack"):
            resources["stack"] = {
                "layers": 32,
                "rows": 18528,
                "per_layer_bytes": 18528 * 3072 * 2,
                "total_bytes": 32 * 18528 * 3072 * 2,
                "peak_bytes": 1000,
            }
        value["resources"] = resources
    return value


def snapshot(config, graph_replays, *, warmed):
    fusion = receipt(config, "fusion", graph_replays, warmed=warmed)
    experiments = receipt(config, "experiment", graph_replays, warmed=warmed)
    features = tp.config_features(config)
    if not (features["conv"] or features["rms"]):
        fusion = None
    if not any(features[name] for name in tp.EXPERIMENT_KERNELS):
        experiments = None
    return {
        "graph_replays": graph_replays,
        "graph_failed": False,
        "fusion": fusion,
        "experiments": experiments,
    }


def state_evidence():
    requests = []
    seen = set()
    for group, pass_index, cap in [("short", None, 8)] + [("long", p, 64) for p in (1, 2)]:
        for case in tp.CASES:
            routes = [[[0, 1, 2, 3, 4, 5, 6, 7, 8, 9] for _ in range(28)]]
            first = {
                "residual": hashlib.sha256(f"{group}{pass_index}{case}first".encode()).hexdigest(),
                "recurrent": hashlib.sha256(f"{group}{pass_index}{case}rec".encode()).hexdigest(),
                "slots": [1] * 32,
            }
            final = {
                "residual": hashlib.sha256(f"{group}{pass_index}{case}final".encode()).hexdigest(),
                "recurrent": hashlib.sha256(f"{group}{pass_index}{case}finalrec".encode()).hexdigest(),
                "slots": [1] * 32,
            }
            reused = [1] if 1 in seen else []
            seen.add(1)
            requests.append(
                {
                    "group": group,
                    "pass": pass_index,
                    "case": case,
                    "cap": cap,
                    "length": 2,
                    "steps": 1,
                    "routes": routes,
                    "route_digest": routes_digest(routes),
                    "output_digest": digest(["out", group, pass_index, case]),
                    "finish": "length",
                    "first": first,
                    "final": final,
                    "used_slots": [1],
                    "reused_slots": reused,
                }
            )
    return {
        "method": "post-timing-fresh-graph-exact-observation",
        "timed_graph_clean": True,
        "clear_count": 15,
        "requests": requests,
        "reused_slots": [1],
    }


def profile(summary=True):
    if not summary:
        return {"available": False, "reason": "RuntimeError: no HIP activity"}
    return {
        "available": True,
        "launch_mode": "graph-fallback",
        "kernel_count": 2,
        "busy_us": 15.0,
        "kernel_span_us": 20.0,
        "uncovered_us": 5.0,
        "gaps_us": 5.0,
        "gap_count": 1,
        "max_gap_us": 5.0,
        "gaps": [{"start_us": 10.0, "duration_us": 5.0}],
        "host_step_us": 100.0,
        "families": {"gemm": {"launches": 1, "summed_us": 10.0, "busy_us": 10.0}},
        "groups": {"graph-fallback": {"launches": 2, "busy_us": 15.0}},
        "top_kernels": [
            {"kernel": "gemm", "launches": 1, "summed_us": 10.0},
            {"kernel": "norm", "launches": 1, "summed_us": 5.0},
        ],
        "trace_sha256": hashlib.sha256(b"trace").hexdigest(),
        "trace_bytes": 100,
        "diagnostic_only": True,
    }


def make_arm(arm, config):
    fusion = config in ("conv", "rms", "both")
    experiment = config in ("stack", "router", "writer")
    graph_replays = 0
    first_request = True

    def snapshots(length, first):
        nonlocal graph_replays
        before = snapshot(config, graph_replays, warmed=not first)
        graph_replays += length - 2 if first else length - 1
        after = snapshot(config, graph_replays, warmed=True)
        return {"before": before, "after": after}

    def request(case, length, *, trial=None, metrics_values=None):
        nonlocal first_request
        dispatch = snapshots(length, first_request)
        first_request = False
        record = {
            "case": case,
            "length": length,
            "digest": token_digest(case),
            "finish": "length",
            "dispatch": dispatch,
        }
        if trial is not None:
            record["trial"] = trial
            record.update(metrics_values)
        return record

    short_requests = [request(case, 8) for case in tp.CASES]
    long_passes = []
    for rep in (1, 2):
        requests = [request(case, 64) for case in tp.CASES]
        long_passes.append(
            {
                "pass": rep,
                "cap": 64,
                "errors": dict(ERRORS),
                "prefix_errors": dict(PREFIX_ERRORS),
                "max_error": max(max(ERRORS.values()), max(PREFIX_ERRORS.values())),
                "signature": digest(["long", arm]),
                "digests": {case: token_digest(case) for case in tp.CASES},
                "finishes": dict.fromkeys(tp.CASES, "length"),
                "lengths": dict.fromkeys(tp.CASES, 64),
                "requests": requests,
            }
        )
    parity = {
        "tokenizer": TOKENIZER,
        "inputs": INPUTS,
        "reference": REFERENCE,
        "short": {
            "cap": 8,
            "errors": dict(ERRORS),
            "max_error": max(ERRORS.values()),
            "signature": digest(["short", arm]),
            "digests": {case: token_digest(case) for case in tp.CASES},
            "finishes": dict.fromkeys(tp.CASES, "length"),
            "lengths": dict.fromkeys(tp.CASES, 8),
            "requests": short_requests,
        },
        "long": long_passes,
        "signature": digest(["long", arm]),
        "repeatable": True,
        "clear_count": 15,
        "max_error": max(max(ERRORS.values()), max(PREFIX_ERRORS.values())),
    }
    timing = {"english": [], "code": [], "clear_count": 6}
    for prompt_index, name in enumerate(TIMED):
        for index in range(tp.TRIALS):
            values = metrics(config, prompt_index + index)
            timing[name].append(
                {
                    "trial": index,
                    "digest": token_digest(name),
                    "length": 64,
                    "finish": "length",
                    **values,
                    "dispatch": request(name, 64)["dispatch"],
                }
            )
    total = graph_replays
    dispatch = {
        "fusion": fusion,
        "config": config,
        "experiments": experiment,
        "expected_calls": tp.expected_calls(arm, config=config, new_mode=True),
        "expected_experiment_calls": tp.expected_experiment_calls(arm, config=config, new_mode=True),
        "requests": 15,
        "trials": 6,
        "graph_replays": total,
        "receipt": receipt(config, "fusion", total) if fusion else None,
        "experiment_receipt": receipt(config, "experiment", total) if experiment else None,
    }
    if fusion:
        value = dispatch["receipt"]
        dispatch.update(
            warmups=value["warmups"],
            captures=value["captures"],
            replays=value["replays"],
            calls=value["calls"],
        )
    return {
        "arm": arm,
        "config": config,
        "stage": "complete",
        "status": "complete",
        "manifest": "1" * 64,
        "identity": IDENTITY,
        "flags": tp.expected_flags(arm, config=config, new_mode=True),
        "wheel": dict(WHEEL),
        "checkpoint": dict(CHECKPOINT),
        "hardware": dict(HARDWARE),
        "compiler": dict(COMPILER),
        "clears": [72] * 21,
        "clear_count": 21,
        "peak_bytes": 1000,
        "parity": parity,
        "timing": timing,
        "dispatch": dispatch,
        "profile": profile(),
        "state_evidence": state_evidence(),
    }


def campaign(root, configs):
    _, _, arms, orders, config_map = tp.campaign_plan(configs)
    for arm in arms:
        save(root / f"{arm}.json", make_arm(arm, config_map[arm]))
    summary = {
        "status": "complete",
        "configs": list(configs),
        "arms": arms,
        "planned_order": arms,
        "orders": orders,
        "order": arms,
        "manifest": "1" * 64,
        "identity": IDENTITY,
        "wheel": dict(WHEEL),
        "checkpoint": dict(CHECKPOINT),
        "hardware": dict(HARDWARE),
        "compiler": dict(COMPILER),
    }
    save(root / "summary.json", summary)
    return arms


@pytest.mark.parametrize(
    "value,expected",
    [
        ("off,conv,rms,both", ("off", "conv", "rms", "both")),
        ("off,stack,router,writer", ("off", "stack", "router", "writer")),
    ],
)
def test_parse_configs_and_plan(value, expected):
    assert tp.parse_configs(value) == expected
    _, configs, arms, orders, config_map = tp.campaign_plan(value)
    assert configs == list(expected)
    assert orders[0] == [f"{name}-1" for name in expected]
    assert orders[1] == [f"{name}-2" for name in reversed(expected)]
    assert arms == orders[0] + orders[1]
    assert config_map[arms[0]] == "off"


@pytest.mark.parametrize(
    "value,match",
    [
        ("conv,rms", "start with off"),
        ("off,conv,conv", "Duplicate"),
        ("off,unknown", "Unknown"),
        ("off,overlap", "deferred"),
        ("off", "at least one"),
    ],
)
def test_parse_configs_rejects_bad_campaigns(value, match):
    with pytest.raises(ValueError, match=match):
        tp.parse_configs(value)


def test_review_new_campaign_per_config_statistics(tmp_path):
    configs = ("off", "conv", "rms", "both", "stack", "router", "writer")
    campaign(tmp_path, configs)
    report = tp.review(tmp_path)
    assert report["action"] == "accept"
    assert set(report["configs"]) == set(configs[1:])
    for config in configs[1:]:
        result = report["configs"][config]
        assert result["verdict"] == "accept" and len(result["orders"]) == 2
        for order in result["orders"]:
            assert order["config"] == config
            assert order["decode_tps_higher_all_prompts"] is True
            english = order["prompts"]["english"]
            assert english["candidate"]["decode_tps"]["median"] > english["off"]["decode_tps"]["median"]
    assert len(report["orders"]) == 2
    assert report["orders"][0]["off"] == "off-1" and report["orders"][1]["off"] == "off-2"
    assert report["summary"]["profiles"]["stack-1"]["available"] is True
    assert report["summary"]["state_evidence_reused_slots"]["off-1"] == [1]


def test_review_new_campaign_warns_and_retains_per_config(tmp_path):
    configs = ("off", "conv", "stack")
    arms = campaign(tmp_path, configs)
    rows = {}
    for arm in arms:
        path = tmp_path / f"{arm}.json"
        rows[arm] = json.loads(path.read_text())
    for trial in rows["stack-1"]["timing"]["english"]:
        trial["decode_tps"] = 1.0
        trial["elapsed"] = 10.0
    for arm, row in rows.items():
        save(tmp_path / f"{arm}.json", row)
    report = tp.review(tmp_path)
    assert report["configs"]["stack"]["verdict"] == "retain-default"
    assert report["configs"]["conv"]["verdict"] == "accept"
    assert any(w["config"] == "stack" and w["metric"] == "elapsed" for w in report["warnings"])
    assert report["action"] == "retain-default"


def test_review_accepts_unavailable_profile_without_timing_fields(tmp_path):
    arms = campaign(tmp_path, ("off", "stack"))
    for arm in arms:
        path = tmp_path / f"{arm}.json"
        row = json.loads(path.read_text())
        row["profile"] = profile(summary=False)
        save(path, row)
    report = tp.review(tmp_path)
    assert report["configs"]["stack"]["verdict"] == "accept"
    assert report["summary"]["profiles"]["stack-1"] == {
        "available": False,
        "launch_mode": None,
    }


def test_review_rejects_partial_receipt_and_off_experiment_tampering(tmp_path):
    first = tmp_path / "first"
    first.mkdir()
    campaign(first, ("off", "conv"))
    row = json.loads((first / "conv-1.json").read_text())
    row["parity"]["short"]["requests"][0]["dispatch"]["after"]["fusion"]["calls"]["rms"] = 1
    save(first / "conv-1.json", row)
    with pytest.raises(ValueError, match="Disabled|last-bound|Wrong"):
        tp.review(first)

    second = tmp_path / "second"
    second.mkdir()
    campaign(second, ("off", "stack"))
    row = json.loads((second / "off-1.json").read_text())
    row["parity"]["short"]["requests"][0]["dispatch"]["before"]["experiments"] = {
        "stack": False,
        "router": False,
        "writer": False,
        "expected": {"stack": 0, "router": 0, "writer": 0},
        "warmups": 0,
        "captures": 0,
        "replays": 0,
        "calls": {"stack": 0, "router": 0, "writer": 0},
        "active": False,
        "failed": False,
        "resources": {},
    }
    save(second / "off-1.json", row)
    with pytest.raises(ValueError, match="Off arm has experiment"):
        tp.review(second)


def test_review_rejects_partial_receipt_flags(tmp_path):
    campaign(tmp_path, ("off", "rms"))
    row = json.loads((tmp_path / "rms-1.json").read_text())
    row["dispatch"]["expected_calls"] = {"conv": 32, "rms": 0}
    save(tmp_path / "rms-1.json", row)
    with pytest.raises(ValueError, match="expected calls|Wrong expected"):
        tp.review(tmp_path)


def test_review_new_campaign_rejects_missing_profile_and_evidence(tmp_path):
    campaign(tmp_path, ("off", "writer"))
    row = json.loads((tmp_path / "writer-1.json").read_text())
    row.pop("profile")
    save(tmp_path / "writer-1.json", row)
    with pytest.raises(ValueError, match="profile"):
        tp.review(tmp_path)

    campaign(tmp_path, ("off", "writer"))
    row = json.loads((tmp_path / "writer-1.json").read_text())
    row.pop("state_evidence")
    save(tmp_path / "writer-1.json", row)
    with pytest.raises(ValueError, match="state evidence"):
        tp.review(tmp_path)


def test_review_rejects_profile_and_state_evidence_tampering(tmp_path):
    campaign(tmp_path, ("off", "router"))
    row = json.loads((tmp_path / "router-1.json").read_text())
    row["profile"] = {"available": False}
    save(tmp_path / "router-1.json", row)
    with pytest.raises(ValueError, match="reason"):
        tp.review(tmp_path)

    campaign(tmp_path, ("off", "router"))
    row = json.loads((tmp_path / "router-1.json").read_text())
    row["state_evidence"]["requests"][0]["final"]["residual"] = "0" * 64
    save(tmp_path / "router-1.json", row)
    with pytest.raises(ValueError, match="Mismatched state evidence"):
        tp.review(tmp_path)

    campaign(tmp_path, ("off", "router"))
    row = json.loads((tmp_path / "router-1.json").read_text())
    row["state_evidence"]["requests"][0]["first"].pop("recurrent")
    save(tmp_path / "router-1.json", row)
    with pytest.raises(ValueError, match="recurrent digest"):
        tp.review(tmp_path)

    for field, match in (("reused_slots", "reused slot"), ("used_slots", "slot")):
        campaign(tmp_path, ("off", "router"))
        row = json.loads((tmp_path / "router-1.json").read_text())
        if field == "reused_slots":
            row["state_evidence"]["requests"][-1]["reused_slots"] = []
            row["state_evidence"]["reused_slots"] = []
            match = "reused"
        else:
            row["state_evidence"]["requests"][0]["used_slots"] = []
            match = "Slot|slot"
        save(tmp_path / "router-1.json", row)
        with pytest.raises(ValueError, match=match):
            tp.review(tmp_path)


def test_review_rejects_missing_duplicate_and_order_mismatch(tmp_path):
    campaign(tmp_path, ("off", "conv"))
    row = json.loads((tmp_path / "conv-1.json").read_text())
    row["flags"]["VLLM_CDNA2_NANO_GATED_RMS"] = "1"
    save(tmp_path / "conv-1.json", row)
    with pytest.raises(ValueError, match="Wrong flags"):
        tp.review(tmp_path)

    campaign(tmp_path, ("off", "conv"))
    (tmp_path / "conv-2.json").unlink()
    with pytest.raises(ValueError, match="Missing arm"):
        tp.review(tmp_path)

    campaign(tmp_path, ("off", "conv"))
    summary = json.loads((tmp_path / "summary.json").read_text())
    summary["orders"][0] = summary["orders"][0][::-1]
    save(tmp_path / "summary.json", summary)
    with pytest.raises(ValueError, match="order plan"):
        tp.review(tmp_path)


def test_arm_environment_new_configs_and_legacy():
    legacy = tp.arm_environment({"PATH": "/bin", "ROCR_VISIBLE_DEVICES": "3"}, "fusion-1")
    assert legacy["VLLM_CDNA2_NANO_CONV_SILU"] == "1"
    assert legacy["VLLM_CDNA2_NANO_GATED_RMS"] == "1"
    assert "VLLM_CDNA2_NANO_STACK_GDP" not in legacy
    conv = tp.arm_environment({"PATH": "/bin"}, "conv-1", config="conv", new_mode=True)
    assert conv["VLLM_CDNA2_NANO_CONV_SILU"] == "1"
    assert conv["VLLM_CDNA2_NANO_GATED_RMS"] == "0"
    assert conv["VLLM_CDNA2_NANO_STACK_GDP"] == "0"
    rms = tp.arm_environment({"PATH": "/bin"}, "rms-2", config="rms", new_mode=True)
    assert rms["VLLM_CDNA2_NANO_CONV_SILU"] == "0"
    assert rms["VLLM_CDNA2_NANO_GATED_RMS"] == "1"
    stack = tp.arm_environment({}, "stack-1", config="stack", new_mode=True)
    assert stack["VLLM_CDNA2_NANO_STACK_GDP"] == "1"
    assert stack["VLLM_CDNA2_NANO_FUSED_ROUTER"] == "0"
    assert stack["VLLM_CDNA2_NANO_FUSED_WRITER"] == "0"
    off = tp.arm_environment({}, "off-2", config="off", new_mode=True)
    assert off["VLLM_CDNA2_NANO_CONV_SILU"] == "0"
    assert off["VLLM_CDNA2_NANO_STACK_GDP"] == "0"
    assert off["ROCR_VISIBLE_DEVICES"] == "0"


def test_controller_new_campaign_plan_and_failure(tmp_path, monkeypatch):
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
        config = arm.rsplit("-", 1)[0]
        row = make_arm(arm, config)
        row.update(
            manifest=summary["manifest"],
            identity=summary["identity"],
            wheel=summary["wheel"],
            checkpoint=summary["checkpoint"],
            hardware=HARDWARE,
            compiler=COMPILER,
        )
        row["profile"] = profile()
        row["state_evidence"] = state_evidence()
        save(out / f"{arm}.json", row)

    configs = ("off", "conv", "rms", "both")
    summary = tp.run("/model", kit, "1" * 64, out, launch=launch, configs=configs)
    assert calls == tp.campaign_plan(configs)[2]
    assert summary["configs"] == list(configs)
    assert tp.review(out)["configs"]["both"]["verdict"] == "accept"
    failed = tmp_path / "failed"

    def stop(arm):
        raise RuntimeError(f"crash {arm}")

    with pytest.raises(RuntimeError, match="crash off-1"):
        tp.run("/model", kit, "1" * 64, failed, launch=stop, configs=("off", "stack"))
    state = json.loads((failed / "summary.json").read_text())
    assert state["status"] == "failed" and state["attempted_order"] == ["off-1"] and state["order"] == []


def test_reset_experiment_state_and_partial_fusion_reset():
    from types import SimpleNamespace as NS

    class FakeGraph:
        def __init__(self):
            self.owner = None
            self.failed = False
            self.replay_count = 9

        def invalidate(self):
            self.owner = None

    class FakeFusion:
        def __init__(self, conv, rms):
            self.value = {
                "conv": conv,
                "rms": rms,
                "expected": {"conv": 32 if conv else 0, "rms": 32 if rms else 0},
                "warmups": 0,
                "captures": 0,
                "replays": 0,
                "calls": {"conv": 0, "rms": 0},
                "active": False,
                "failed": False,
            }

        def receipt(self):
            return dict(self.value)

    class FakeExperiment:
        def __init__(self, config):
            features = tp.config_features(config)
            self.value = {
                "stack": features["stack"],
                "router": features["router"],
                "writer": features["writer"],
                "expected": tp.expected_experiment_calls("off-1", config=config, new_mode=True),
                "warmups": 0,
                "captures": 0,
                "replays": 0,
                "calls": {name: 0 for name in tp.EXPERIMENT_KERNELS},
                "active": False,
                "failed": False,
                "resources": {},
            }

        def receipt(self):
            return dict(self.value)

    stale = FakeExperiment("stack")
    ordered = NS(experiments=stale)
    target = NS(decode_graph=FakeGraph(), model=NS(ordered=ordered))
    created = []

    def factory():
        created.append(FakeExperiment("stack"))
        return created[-1]

    fresh = tp.reset_experiment_state(target, "stack-1", factory, config="stack", new_mode=True)
    assert fresh is ordered.experiments is created[0] and fresh is not stale
    assert target.decode_graph.replay_count == 0

    off_ordered = NS()
    off_target = NS(decode_graph=FakeGraph(), model=NS(ordered=off_ordered))
    assert (
        tp.reset_experiment_state(
            off_target,
            "off-2",
            lambda: pytest.fail("created off experiment"),
            config="off",
            new_mode=True,
        )
        is None
    )
    with pytest.raises(ValueError, match="Off arm has experiment"):
        tp.reset_experiment_state(
            NS(decode_graph=FakeGraph(), model=NS(ordered=NS(experiments=stale))),
            "off-2",
            lambda: pytest.fail("created off experiment"),
            config="off",
            new_mode=True,
        )

    for config, conv, rms in (("conv", True, False), ("rms", False, True)):
        partial = FakeFusion(conv, rms)
        fusion_target = NS(decode_graph=FakeGraph(), model=NS(ordered=NS(fusion=None)))
        fresh_fusion = tp.reset_qualification_state(
            fusion_target,
            f"{config}-1",
            lambda conv=conv, rms=rms: FakeFusion(conv, rms),
            config=config,
            new_mode=True,
        )
        assert fresh_fusion.receipt()["conv"] is conv and fresh_fusion.receipt()["rms"] is rms
        assert fresh_fusion.receipt()["calls"] == {"conv": 0, "rms": 0}
        del partial
