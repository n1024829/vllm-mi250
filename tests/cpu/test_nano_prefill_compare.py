"""Offline review and controller gates for the Nano prefill comparison."""

import json
from hashlib import sha256

import pytest

from scripts import nano_prefill_compare as pc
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


def token_digest(case):
    return digest(["tokens", case])


def make_arm(arm, config=None, *, peak=None):
    from vllm_cdna2.models.mistral5_nano import performance

    config = config or pc.validate_config()
    candidate = arm.startswith("candidate")
    state = {"graph_replays": 0, "prefill_count": 0}
    captures_all = []
    sequence = []

    def snapshot():
        return {
            "graph_replays": state["graph_replays"],
            "graph_failed": False,
            "prefill_count": state["prefill_count"],
            "fusion": None,
            "index": config["candidate_index"] if candidate else "scalar",
        }

    def request(
        case,
        prompt_length,
        length,
        value,
        *,
        finish="length",
        captures=None,
        observer=False,
        extra=None,
        cold=False,
    ):
        before = snapshot()
        if captures is None:
            if config["graph"] and not observer:
                captures = [0.1, 0.2] if cold else []
            else:
                captures = []
        captures = list(captures)
        if config["graph"] and not observer:
            state["graph_replays"] += pc.expected_graph_replay_delta(prompt_length, length, captures)
        if not observer:
            state["prefill_count"] += pc.expected_prefill_delta(prompt_length)
        after = snapshot()
        record = {
            "case": case,
            "prompt_length": prompt_length,
            "length": length,
            "digest": value,
            "finish": finish,
            "captures": captures,
            "dispatch": {"before": before, "after": after},
            "profiled": False,
        }
        if extra:
            record.update(extra)
        sequence.append(record)
        return record

    initial = snapshot()
    short_requests = []
    for name in pc.SEALED:
        prompt_length = len(pc.SEALED_PROMPT[name])
        short_requests.append(request(name, prompt_length, 8, token_digest(name)))
    short_max = max(ERRORS.values())
    short = {
        "cap": 8,
        "errors": dict(ERRORS),
        "max_error": short_max,
        "signature": digest(["short", "same"]),
        "digests": {name: token_digest(name) for name in pc.SEALED},
        "finishes": dict.fromkeys(pc.SEALED, "length"),
        "lengths": dict.fromkeys(pc.SEALED, 8),
        "requests": short_requests,
    }
    long_passes = []
    for rep in (1, 2):
        requests = []
        for name in pc.SEALED:
            prompt_length = len(pc.SEALED_PROMPT[name])
            requests.append(request(name, prompt_length, 64, token_digest(name)))
        long_passes.append(
            {
                "pass": rep,
                "cap": 64,
                "errors": dict(ERRORS),
                "prefix_errors": dict(PREFIX_ERRORS),
                "max_error": max(max(ERRORS.values()), max(PREFIX_ERRORS.values())),
                "signature": digest(["long", "same"]),
                "digests": {name: token_digest(name) for name in pc.SEALED},
                "finishes": dict.fromkeys(pc.SEALED, "length"),
                "lengths": dict.fromkeys(pc.SEALED, 64),
                "requests": requests,
            }
        )
    route_cases = {}
    route_digests = {}
    for name in pc.SEALED:
        prompt_length = len(pc.SEALED_PROMPT[name])
        route_digest = digest(["route", name])
        route_digests[name] = route_digest
        record = request(
            name,
            prompt_length,
            8,
            token_digest(name),
            observer=True,
            extra={
                "observer": True,
                "route_digest": route_digest,
                "route_calls": pc.ROUTED_LAYERS * 8,
                "route_rows": pc.ROUTED_LAYERS * (prompt_length + 7),
            },
        )
        route_cases[name] = record
    route = {
        "cases": route_cases,
        "signature": digest(route_digests),
        "clear_count": len(pc.SEALED),
    }
    boundary = {}
    boundary_outputs = {}
    for case in pc.BOUNDARY:
        info = pc.WORKLOADS[case]
        if info["fixture"] == "natural":
            prompt_digest = digest(["natural-prompt", info["length"]])
        else:
            prompt_digest = digest(pc.repeated_prompt(info["length"]))
        value = performance.BOUNDARY_OUTPUT if case == "boundary-4088" else digest(["boundary", case])
        boundary_outputs[case] = value
        scores = [-0.5] * info["cap"]
        boundary[case] = request(
            case,
            info["length"],
            info["cap"],
            value,
            extra={
                "prompt_digest": prompt_digest,
                "cap": info["cap"],
                "ignore_eos": True,
                "scores": scores,
                "first_decode": digest(["first-decode", case]),
            },
        )
    timing = {"clear_count": pc.TIMING_CLEARS}
    for case in pc.BOUNDARY:
        info = pc.WORKLOADS[case]
        base = 0.5 + info["length"] / 1000.0
        factor = 0.8 if candidate else 1.0

        def metrics(ttft, phase):
            device_prefill = ttft * 0.6
            decode_tps = 10.0
            elapsed = ttft + (info["cap"] - 1) / decode_tps
            return {
                "ttft": ttft,
                "prompt_tps": info["length"] / ttft,
                "device_prefill": device_prefill,
                "elapsed": elapsed,
                "decode_tps": decode_tps,
                "output_tps": info["cap"] / elapsed,
            }

        first = request(
            case,
            info["length"],
            info["cap"],
            boundary_outputs[case],
            captures=[0.1, 0.2] if config["graph"] else [],
            extra={"phase": "first", **metrics(base * factor * 1.05, "first")},
        )
        warm = []
        for index in range(pc.TRIALS):
            trial = request(
                case,
                info["length"],
                info["cap"],
                boundary_outputs[case],
                extra={
                    "phase": "warm",
                    "trial": index,
                    **metrics(base * factor * (1 + 0.0001 * index), "warm"),
                },
            )
            warm.append(trial)
        timing[case] = {"first": first, "warm": warm}
    for record in sequence:
        captures_all.extend(record.get("captures", []))
    expected_prefill = sum(
        pc.expected_prefill_delta(record["prompt_length"])
        for record in sequence
        if not record.get("observer")
    )
    dispatch = {
        "prefill": True,
        "graph": bool(config["graph"]),
        "index": pc.expected_index(arm, config),
        "requests": len(sequence),
        "parity_requests": pc.PARITY_CLEARS,
        "timing_requests": pc.TIMING_CLEARS,
        "graph_replays": state["graph_replays"],
        "prefill_count": state["prefill_count"],
        "captures": len(captures_all),
        "expected_prefill_count": expected_prefill,
    }
    return {
        "arm": arm,
        "stage": "complete",
        "status": "complete",
        "config": config,
        "manifest": "1" * 64,
        "identity": IDENTITY,
        "flags": pc.expected_flags(arm, **config),
        "wheel": dict(WHEEL),
        "checkpoint": dict(CHECKPOINT),
        "hardware": dict(HARDWARE),
        "compiler": dict(COMPILER),
        "clears": [72] * pc.CLEARS,
        "clear_count": pc.CLEARS,
        "peak_bytes": peak if peak is not None else (1000 if candidate else 1200),
        "capture_seconds": captures_all,
        "initial": initial,
        "parity": {
            "tokenizer": TOKENIZER,
            "inputs": INPUTS,
            "reference": REFERENCE,
            "short": short,
            "long": long_passes,
            "route": route,
            "boundary": boundary,
            "boundary_clear_count": len(pc.BOUNDARY),
            "signature": long_passes[0]["signature"],
            "repeatable": True,
            "clear_count": pc.PARITY_CLEARS,
            "max_error": max(short_max, long_passes[0]["max_error"]),
        },
        "timing": timing,
        "dispatch": dispatch,
    }


def build(root, *, config=None):
    config = config or pc.validate_config()
    arms = {arm: make_arm(arm, config) for arm in pc.ARMS}
    write(root, arms)
    return arms


def write(root, arms):
    for arm, row in arms.items():
        save(root / f"{arm}.json", row)


def test_review_accepts_paired_improvement(tmp_path):
    build(tmp_path)
    report = pc.review(tmp_path)
    assert report["action"] == "accept" and report["warnings"] == []
    assert [order["order"] for order in report["orders"]] == [
        ["control-1", "candidate-1"],
        ["candidate-2", "control-2"],
    ]
    for order in report["orders"]:
        for name in pc.BOUNDARY:
            entry = order["workloads"][name]
            assert entry["candidate"]["ttft"]["median"] < entry["control"]["ttft"]["median"]
            assert entry["delta"]["ttft"] < 0
            assert entry["first"]["candidate"]["capture_seconds"] > 0
        assert order["peak_bytes"]["candidate"] == 1000
        assert order["peak_bytes"]["control"] == 1200
        assert order["peak_bytes"]["delta"] == -200
    assert report["summary"]["ttft_improved_all_orders_boundary"] is True
    assert report["summary"]["decode_regressed"] is False
    assert report["summary"]["memory_regressed"] is False
    assert "summary" in report


def set_ttft(trial, length, cap, ttft):
    trial["ttft"] = ttft
    trial["prompt_tps"] = length / ttft
    trial["device_prefill"] = ttft * 0.6
    trial["elapsed"] = max(trial["elapsed"], ttft + (cap - 1) / 10.0)
    trial["decode_tps"] = (cap - 1) / (trial["elapsed"] - ttft) if trial["elapsed"] > ttft else 10.0
    trial["output_tps"] = cap / trial["elapsed"]


def test_review_retains_default_on_regressions(tmp_path):
    arms = build(tmp_path)
    for index in range(pc.TRIALS):
        trial = arms["candidate-2"]["timing"]["boundary-4088"]["warm"][index]
        set_ttft(trial, 4088, 8, trial["ttft"] * 2)
    write(tmp_path, arms)
    report = pc.review(tmp_path)
    assert report["action"] == "retain-default"
    assert report["summary"]["ttft_improved_all_orders_boundary"] is False

    arms = build(tmp_path)
    for trial in arms["candidate-1"]["timing"]["p511"]["warm"]:
        trial["decode_tps"] *= 0.5
        trial["output_tps"] = trial["length"] / trial["elapsed"]
    write(tmp_path, arms)
    report = pc.review(tmp_path)
    assert report["action"] == "retain-default"
    assert report["summary"]["decode_regressed"] is True
    assert any(warning["metric"] == "decode_tps" for warning in report["warnings"])

    arms = build(tmp_path)
    arms["candidate-2"]["peak_bytes"] = 5000
    write(tmp_path, arms)
    report = pc.review(tmp_path)
    assert report["action"] == "retain-default"
    assert report["summary"]["memory_regressed"] is True
    assert any(warning["metric"] == "peak_bytes" for warning in report["warnings"])


def test_review_rejects_bad_parity_and_non_repeatable(tmp_path):
    arms = build(tmp_path)
    arms["candidate-1"]["parity"]["short"]["errors"]["english"] = 0.1001
    write(tmp_path, arms)
    with pytest.raises(ValueError, match="bound"):
        pc.review(tmp_path)

    arms = build(tmp_path)
    arms["control-1"]["parity"]["long"][1]["signature"] = digest(["other"])
    write(tmp_path, arms)
    with pytest.raises(ValueError, match="Non-repeatable"):
        pc.review(tmp_path)


def test_review_rejects_route_boundary_and_state_drift(tmp_path):
    arms = build(tmp_path)
    arms["candidate-1"]["parity"]["route"]["cases"]["english"]["route_digest"] = "0" * 64
    write(tmp_path, arms)
    with pytest.raises(ValueError, match="route signature|Mismatched route"):
        pc.review(tmp_path)

    arms = build(tmp_path)
    arms["candidate-2"]["parity"]["boundary"]["boundary-4088"]["digest"] = "0" * 64
    write(tmp_path, arms)
    with pytest.raises(ValueError, match="4K output drift|boundary output"):
        pc.review(tmp_path)

    arms = build(tmp_path)
    arms["candidate-1"]["parity"]["boundary"]["p513"]["scores"][0] = 1.0
    write(tmp_path, arms)
    with pytest.raises(ValueError, match="Boundary score drift"):
        pc.review(tmp_path)

    arms = build(tmp_path)
    arms["candidate-1"]["parity"]["boundary"]["p511"]["first_decode"] = digest(["drift"])
    write(tmp_path, arms)
    with pytest.raises(ValueError, match="first decode state"):
        pc.review(tmp_path)

    arms = build(tmp_path)
    arms["control-2"]["parity"]["boundary"]["p512"]["prompt_digest"] = digest(["other"])
    write(tmp_path, arms)
    with pytest.raises(ValueError, match="Changed repeated prompt|Mismatched prompt"):
        pc.review(tmp_path)


def test_review_rejects_dispatch_clear_and_capture_drift(tmp_path):
    arms = build(tmp_path)
    arms["candidate-1"]["timing"]["p511"]["warm"][0]["dispatch"]["after"]["prefill_count"] += 1
    write(tmp_path, arms)
    with pytest.raises(ValueError, match="prefill delta|Discontinuous"):
        pc.review(tmp_path)

    arms = build(tmp_path)
    arms["candidate-2"]["parity"]["boundary"]["p513"]["captures"] = [0.1]
    write(tmp_path, arms)
    with pytest.raises(ValueError, match="first-use|Discontinuous|Wrong"):
        pc.review(tmp_path)

    arms = build(tmp_path)
    arms["control-1"]["clears"] = arms["control-1"]["clears"][:-1]
    write(tmp_path, arms)
    with pytest.raises(ValueError, match="clear"):
        pc.review(tmp_path)

    arms = build(tmp_path)
    arms["candidate-1"]["capture_seconds"].append(0.3)
    write(tmp_path, arms)
    with pytest.raises(ValueError, match="capture count"):
        pc.review(tmp_path)

    arms = build(tmp_path)
    arms["control-1"]["timing"]["p513"]["warm"][0]["dispatch"]["after"]["graph_replays"] -= 1
    write(tmp_path, arms)
    with pytest.raises(ValueError, match="Wrong graph replay delta"):
        pc.review(tmp_path)

    arms = build(tmp_path)
    arms["candidate-2"]["timing"]["p2049"]["first"]["captures"] = []
    write(tmp_path, arms)
    with pytest.raises(ValueError, match="Missing first-use capture|Wrong graph replay delta"):
        pc.review(tmp_path)


def test_review_rejects_removed_prefill_tile_snapshot_and_dispatch(tmp_path):
    arms = build(tmp_path)
    arms["control-1"]["dispatch"]["tile"] = 64
    write(tmp_path, arms)
    with pytest.raises(ValueError, match="Removed prefill tile dispatch"):
        pc.review(tmp_path)

    arms = build(tmp_path)
    arms["candidate-1"]["parity"]["boundary"]["p511"]["dispatch"]["before"]["ordered_tile"] = 32
    write(tmp_path, arms)
    with pytest.raises(ValueError, match="Removed prefill tile snapshot"):
        pc.review(tmp_path)


def test_review_rejects_missing_duplicate_config_and_identity(tmp_path):
    arms = build(tmp_path)
    (tmp_path / "control-2.json").unlink()
    with pytest.raises(ValueError, match="Missing arm"):
        pc.review(tmp_path)

    arms = build(tmp_path)
    save(tmp_path / "duplicate.json", arms["control-1"])
    with pytest.raises(ValueError, match="Duplicate arm"):
        pc.review(tmp_path)
    (tmp_path / "duplicate.json").unlink()

    for key, value in (
        ("identity", "9" * 64),
        ("hardware", {**HARDWARE, "device": "AMD Instinct MI210", "count": 2}),
        ("compiler", {**COMPILER, "triton": "3.7.0"}),
        ("wheel", {"name": "other.whl", "sha256": "b" * 64}),
        ("checkpoint", {**CHECKPOINT, "revision": "other"}),
    ):
        arms = build(tmp_path)
        arms["candidate-1"][key] = value
        write(tmp_path, arms)
        with pytest.raises(ValueError, match="Mismatched|Wrong|Missing"):
            pc.review(tmp_path)

    arms = build(tmp_path)
    arms["candidate-1"]["config"] = pc.validate_config(candidate_index="mfma", graph=1)
    write(tmp_path, arms)
    with pytest.raises(ValueError, match="Mismatched comparison config|Wrong flags"):
        pc.review(tmp_path)

    arms = build(tmp_path)
    arms["candidate-1"]["config"] = {**pc.validate_config(), "candidate_tile": 16}
    write(tmp_path, arms)
    with pytest.raises(ValueError, match="Removed prefill tile config"):
        pc.review(tmp_path)

    arms = build(tmp_path)
    arms["candidate-1"]["flags"]["VLLM_CDNA2_NANO_PREFILL_TILE"] = "64"
    write(tmp_path, arms)
    with pytest.raises(ValueError, match="Wrong flags"):
        pc.review(tmp_path)

    arms = build(tmp_path)
    arms["control-2"]["tile_env"] = None
    write(tmp_path, arms)
    with pytest.raises(ValueError, match="Removed prefill tile field"):
        pc.review(tmp_path)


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
        row = make_arm(arm, summary["config"])
        row.update(
            manifest=summary["manifest"],
            identity=summary["identity"],
            wheel=summary["wheel"],
            checkpoint=summary["checkpoint"],
            hardware=HARDWARE,
            compiler=COMPILER,
        )
        save(out / f"{arm}.json", row)

    summary = pc.run("/model", kit, "1" * 64, out, launch=launch)
    assert calls == list(pc.ARMS)
    assert summary["status"] == "complete" and summary["order"] == list(pc.ARMS)
    assert summary["config"] == pc.validate_config()
    assert summary["identity"] == digest(identity)
    assert summary["hardware"] == HARDWARE and summary["compiler"] == COMPILER
    assert pc.review(out)["action"] == "accept"

    failed = tmp_path / "failed"

    def stop(arm):
        raise RuntimeError(f"crash {arm}")

    with pytest.raises(RuntimeError, match="crash control-1"):
        pc.run("/model", kit, "1" * 64, failed, launch=stop)
    state = json.loads((failed / "summary.json").read_text())
    assert state["status"] == "failed"
    assert state["attempted_order"] == ["control-1"] and state["order"] == []


def test_arm_environment_preserves_slurm_visibility_and_rollback_defaults():
    from vllm_cdna2.models.mistral5_nano import run_4k

    source = {
        "PATH": "/bin",
        "ROCR_VISIBLE_DEVICES": "5",
        "VLLM_CDNA2_NANO_GRAPH_4K": "0",
        "VLLM_CDNA2_FUSION": "A",
        "VLLM_CDNA2_OTHER": "keep-out",
    }
    env = pc.arm_environment(source, "candidate-1", "mfma", 1)
    assert env["VLLM_CDNA2_NANO_PREFILL_KERNEL"] == "off"
    assert env["ROCR_VISIBLE_DEVICES"] == "5" and env["PATH"] == "/bin"
    for key, value in run_4k.ENV.items():
        if key in ("ROCR_VISIBLE_DEVICES", "VLLM_CDNA2_NANO_INDEX"):
            continue
        assert env[key] == value
    assert env["VLLM_CDNA2_NANO_4K"] == "1"
    assert env["VLLM_CDNA2_NANO_PREFILL_4K"] == "1"
    assert env["VLLM_CDNA2_NANO_GRAPH_4K"] == "1"
    assert env["VLLM_CDNA2_NANO_INDEX"] == "mfma"
    assert env["VLLM_CDNA2_NANO_CONV_SILU"] == "0"
    assert env["VLLM_CDNA2_NANO_GATED_RMS"] == "0"
    assert "VLLM_CDNA2_NANO_PREFILL_TILE" not in env
    assert "VLLM_CDNA2_FUSION" not in env and "VLLM_CDNA2_OTHER" not in env
    control = pc.arm_environment(source, "control-2", "mfma", 1)
    assert control["VLLM_CDNA2_NANO_INDEX"] == "scalar"
    assert "ROCR_VISIBLE_DEVICES" in env and "ROCR_VISIBLE_DEVICES" in control
    absent = pc.arm_environment({"PATH": "/bin"}, "control-2", "scalar", 0)
    assert absent["ROCR_VISIBLE_DEVICES"] == "0"
    assert absent["VLLM_CDNA2_NANO_GRAPH_4K"] == "0"
    assert "VLLM_CDNA2_NANO_PREFILL_TILE" not in absent
    with pytest.raises(ValueError, match="Removed prefill tile flag"):
        pc.arm_environment({**source, "VLLM_CDNA2_NANO_PREFILL_TILE": "32"}, "candidate-1", "scalar", 1)


def test_prefill_profile_and_workload_fixtures():
    assert pc.expected_prefill_delta(511) == 40
    assert pc.expected_prefill_delta(512) == 40
    assert pc.expected_prefill_delta(513) == 40
    assert pc.expected_prefill_delta(2048) == 160
    assert pc.expected_prefill_delta(2049) == 160
    assert pc.expected_prefill_delta(3968) == 320
    assert pc.expected_prefill_delta(4088) == 320
    assert (
        pc.repeated_prompt(4088)
        == __import__("vllm_cdna2.models.mistral5_nano.qualification", fromlist=["boundaries"]).boundaries()
    )

    class Tokenizer:
        def encode(self, text):
            return [1] + [100 + index % 17 for index in range(len(text))]

    prompt = pc.workload_prompt("natural-3968", Tokenizer())
    assert len(prompt) == 3968 and prompt[0] == 1


def test_reset_qualification_state_rollback():
    from types import SimpleNamespace as NS

    class FakeGraph:
        def __init__(self, *, owner=None, failed=False, replay_count=9):
            self.owner = owner
            self.failed = failed
            self.replay_count = replay_count
            self.invalidated = 0

        def invalidate(self):
            self.invalidated += 1
            self.owner = None

    config = pc.validate_config(candidate_index="scalar", graph=1)
    control_order = NS(prefill_count=5)
    graph = FakeGraph(owner=object(), replay_count=9)
    target = NS(decode_graph=graph, model=NS(ordered=control_order))
    assert pc.reset_qualification_state(target, "control-2", config) is graph
    assert graph.invalidated == 1 and graph.owner is None and graph.replay_count == 0
    assert control_order.prefill_count == 0
    assert not hasattr(control_order, "prefill_tile") and not hasattr(control_order, "fusion")

    candidate_order = NS(prefill_count=4)
    target = NS(decode_graph=FakeGraph(), model=NS(ordered=candidate_order))
    pc.reset_qualification_state(target, "candidate-1", config)
    assert candidate_order.prefill_count == 0 and not hasattr(candidate_order, "prefill_tile")

    with pytest.raises(ValueError, match="Removed prefill tile attribute"):
        pc.reset_qualification_state(
            NS(decode_graph=FakeGraph(), model=NS(ordered=NS(prefill_count=0, prefill_tile=64))),
            "candidate-1",
            config,
        )
    with pytest.raises(ValueError, match="Removed prefill tile attribute"):
        pc.reset_qualification_state(
            NS(decode_graph=FakeGraph(), model=NS(ordered=NS(prefill_count=0, prefill_tile=64))),
            "control-1",
            config,
        )
    with pytest.raises(ValueError, match="Fusion dispatch"):
        pc.reset_qualification_state(
            NS(decode_graph=FakeGraph(), model=NS(ordered=NS(prefill_count=0, fusion=object()))),
            "control-1",
            config,
        )
    with pytest.raises(ValueError, match="Unexpected prefill tile counter"):
        pc.reset_qualification_state(
            NS(decode_graph=FakeGraph(), model=NS(ordered=NS(prefill_count=0, tile_count=0))),
            "control-1",
            config,
        )
    off = pc.validate_config(candidate_index="scalar", graph=0)
    with pytest.raises(ValueError, match="Decode graph present"):
        pc.reset_qualification_state(
            NS(decode_graph=FakeGraph(), model=NS(ordered=NS(prefill_count=0))), "control-1", off
        )
    off_order = NS(prefill_count=0)
    assert (
        pc.reset_qualification_state(NS(decode_graph=None, model=NS(ordered=off_order)), "control-1", off)
        is None
    )


@pytest.mark.parametrize(
    "index,graph",
    [("scalar", 1), ("mfma", 0), ("mfma", 1), ("prepared", 1)],
)
def test_review_accepts_supported_candidate_configs(tmp_path, index, graph):
    config = pc.validate_config(candidate_index=index, graph=graph)
    build(tmp_path, config=config)
    report = pc.review(tmp_path)
    assert report["action"] == "accept"
    assert report["summary"]["config"] == config
    for order in report["orders"]:
        if graph:
            assert all(
                entry["first"]["candidate"]["capture_seconds"] > 0 for entry in order["workloads"].values()
            )
        else:
            assert all(
                entry["first"]["candidate"]["capture_seconds"] == 0 for entry in order["workloads"].values()
            )


def test_invalid_config_and_cli_choices():
    for kwargs in (
        {"candidate_index": "other"},
        {"graph": 2},
        {"graph": True},
    ):
        with pytest.raises(ValueError):
            pc.validate_config(**kwargs)
    with pytest.raises(TypeError):
        pc.validate_config(candidate_tile=32)
    with pytest.raises(ValueError, match="Removed prefill tile config"):
        pc.check_config({"candidate_tile": 32, "candidate_index": "scalar", "graph": 1})
    with pytest.raises(ValueError, match="Invalid comparison config"):
        pc.check_config({"candidate_index": "scalar"})
    with pytest.raises(SystemExit):
        pc.main(["run", "model", "kit", "sha", "out", "--candidate-tile", "32"])


def test_review_rejects_summary_config_mismatch(tmp_path):
    build(tmp_path)
    save(
        tmp_path / "summary.json",
        {"config": pc.validate_config(candidate_index="mfma", graph=1)},
    )
    with pytest.raises(ValueError, match="Summary config mismatch"):
        pc.review(tmp_path)


class FakeRouteArray:
    def __init__(self, rows, value):
        self.shape = (rows, 10)
        self._bytes = bytes((value + index) % 256 for index in range(rows * 10))

    def tobytes(self):
        return self._bytes


class FakeRoutes:
    def __init__(self, rows, value=0):
        self.rows = rows
        self.value = value

    def __len__(self):
        return self.rows

    def detach(self):
        return self

    def contiguous(self):
        return self

    def cpu(self):
        return self

    def to(self, mask):
        self.mask = mask
        return self

    def numpy(self):
        return FakeRouteArray(self.rows, self.value)


def test_route_observer_accepts_real_nano_layer_indices_and_is_deterministic():
    from vllm_cdna2.models.mistral5_nano.layout import config

    pattern = config()["hybrid_layer_pattern"]
    non_e = {index for index, kind in enumerate(pattern) if kind != "E"}
    expert_only = {index for index, kind in enumerate(pattern) if kind == "E"}
    valid = pc.nano_layer_indices()
    routed = pc.routed_layer_indices()
    assert valid == non_e and 44 == len(valid) and valid.isdisjoint(expert_only)
    assert routed <= valid and len(routed) == pc.ROUTED_LAYERS == 28
    assert max(valid) == 71 and 71 in valid and 71 not in routed
    assert {5, 41, 48, 66} <= routed
    pc.check_layer_inventory()

    observer, digest_state, state = pc.route_observer("int32")
    for layer in sorted(routed):
        observer(f"layers.{layer}.", "*", None, FakeRoutes(2, layer), None, None)
    assert state == {"calls": 28, "rows": 56}
    first = digest_state.hexdigest()

    observer, digest_state, state = pc.route_observer("int32")
    for layer in sorted(routed):
        observer(f"layers.{layer}.", "*", None, FakeRoutes(2, layer), None, None)
    assert digest_state.hexdigest() == first and state == {"calls": 28, "rows": 56}

    # High non-E indices (including non-route layer 71) are valid layers.
    for layer in (0, 41, 48, 66, 71):
        observer, digest_state, state = pc.route_observer("int32")
        observer(f"layers.{layer}.", "M", None, FakeRoutes(1, layer), None, None)
        assert state == {"calls": 1, "rows": 1}

    # Routes=None blocks (non-MoE layers) remain ignored without layer parsing.
    observer, digest_state, state = pc.route_observer("int32")
    observer("layers.71.", "-", None, None, None, None)
    assert state == {"calls": 0, "rows": 0} and digest_state.hexdigest() == sha256().hexdigest()

    # A changed route tensor changes the digest; calls and rows accumulate.
    observer_a, digest_a, state_a = pc.route_observer("int32")
    observer_a("layers.41.", "*", None, FakeRoutes(3, 1), None, None)
    observer_a("layers.66.", "*", None, FakeRoutes(1, 2), None, None)
    observer_b, digest_b, state_b = pc.route_observer("int32")
    observer_b("layers.41.", "*", None, FakeRoutes(3, 1), None, None)
    observer_b("layers.66.", "*", None, FakeRoutes(1, 3), None, None)
    assert state_a == state_b == {"calls": 2, "rows": 4}
    assert digest_a.hexdigest() != digest_b.hexdigest()


def test_route_observer_rejects_invalid_and_expert_only_layers():
    from vllm_cdna2.models.mistral5_nano.layout import config

    pattern = config()["hybrid_layer_pattern"]
    expert_only = [index for index, kind in enumerate(pattern) if kind == "E"]
    assert expert_only and 6 in expert_only and 67 in expert_only
    for index in expert_only:
        observer, digest_state, state = pc.route_observer("int32")
        with pytest.raises(ValueError, match="Unexpected observer layer"):
            observer(f"layers.{index}.", "*", None, FakeRoutes(1, index), None, None)
        assert state == {"calls": 0, "rows": 0} and digest_state.hexdigest() == sha256().hexdigest()
    for prefix in ("layers.-1.", "layers.72.", "layers.999.", "layers.04x.", "layers.", "other.5."):
        observer, digest_state, state = pc.route_observer("int32")
        with pytest.raises(ValueError, match="Unexpected observer"):
            observer(prefix, "*", None, FakeRoutes(1, 1), None, None)
        assert state == {"calls": 0, "rows": 0} and digest_state.hexdigest() == sha256().hexdigest()


def test_review_rejects_route_call_and_row_count_drift(tmp_path):
    arms = build(tmp_path)
    arms["candidate-1"]["parity"]["route"]["cases"]["english"]["route_calls"] += 1
    write(tmp_path, arms)
    with pytest.raises(ValueError, match="Wrong route call count"):
        pc.review(tmp_path)

    arms = build(tmp_path)
    arms["candidate-2"]["parity"]["route"]["cases"]["maths"]["route_rows"] += 1
    write(tmp_path, arms)
    with pytest.raises(ValueError, match="Wrong route row count"):
        pc.review(tmp_path)


def test_layer_inventory_matches_routed_layers_for_all_cases():
    assert pc.ROUTED_LAYERS == len(pc.routed_layer_indices()) == 28
    assert 44 == len(pc.nano_layer_indices())
    assert max(pc.nano_layer_indices()) == 71


def dispatch_record(prompt_length, length, captures, *, graph_delta=None, prefill_delta=None):
    if prefill_delta is None:
        prefill_delta = pc.expected_prefill_delta(prompt_length)
    if graph_delta is None:
        graph_delta = pc.expected_graph_replay_delta(prompt_length, length, captures)

    def state(replays, prefills):
        return {
            "graph_replays": replays,
            "graph_failed": False,
            "prefill_count": prefills,
            "fusion": None,
            "index": "scalar",
        }

    return {
        "case": "boundary",
        "prompt_length": prompt_length,
        "length": length,
        "digest": token_digest("english"),
        "finish": "length",
        "captures": list(captures),
        "dispatch": {"before": state(0, 0), "after": state(graph_delta, prefill_delta)},
        "observer": False,
        "profiled": False,
    }


@pytest.mark.parametrize(
    "prompt_length,tail",
    [
        (4, 0),
        (511, 0),
        (512, 0),
        (513, 1),
        (1025, 1),
        (2048, 0),
        (2049, 1),
        (3968, 0),
        (4088, 0),
    ],
)
def test_single_row_prefill_chunks(prompt_length, tail):
    assert pc.single_row_prefill_chunks(prompt_length) == tail
    assert pc.single_row_prefill_chunks(prompt_length) == sum(
        size == 1 for size in pc.prefill_profile.chunks(prompt_length)
    )


@pytest.mark.parametrize(
    "prompt_length,length",
    [(511, 8), (512, 8), (513, 8), (2048, 8), (2049, 8), (513, 128), (2049, 128)],
)
@pytest.mark.parametrize("captures", [[], [0.1], [0.1, 0.2]])
def test_expected_graph_replay_delta_and_check_dispatch_tail(prompt_length, length, captures):
    config = pc.validate_config()
    tail = pc.single_row_prefill_chunks(prompt_length)
    total = (length - 1) + tail
    expected = total - 1 if captures else total
    assert pc.expected_graph_replay_delta(prompt_length, length, captures) == expected
    record = dispatch_record(prompt_length, length, captures, graph_delta=expected)
    pc.check_dispatch("control-1", config, record)
    legacy = length - 2 if captures else length - 1
    if legacy != expected:
        bad = dispatch_record(prompt_length, length, captures, graph_delta=legacy)
        with pytest.raises(ValueError, match="Wrong graph replay delta"):
            pc.check_dispatch("control-1", config, bad)


def test_graph_replay_tail_cases_cover_limit_changes_warmup_and_replay():
    config = pc.validate_config()
    # Width-limit change warms and captures the body: one uncounted warmup.
    cases = [
        (511, 8, [0.1], 6),  # limit 128 -> 2048, body capture
        (512, 8, [], 7),
        (513, 8, [], 8),  # prefill one-row tail replays captured graph
        (2048, 8, [0.1], 6),  # limit 2048 -> 4096, body capture
        (2049, 8, [], 8),  # tail replays captured graph
        (2049, 8, [0.1], 7),  # if the width change first appears at 2049
        (2049, 8, [0.1, 0.2], 7),  # invalidated first use, body+head capture
        (513, 8, [0.1, 0.2], 7),  # timing first after full invalidation
    ]
    for prompt_length, length, captures, expected in cases:
        assert pc.expected_graph_replay_delta(prompt_length, length, captures) == expected
        pc.check_dispatch(
            "control-1",
            config,
            dispatch_record(prompt_length, length, captures, graph_delta=expected),
        )
        with pytest.raises(ValueError, match="Wrong graph replay delta|Unexpected capture"):
            pc.check_dispatch(
                "control-1",
                config,
                dispatch_record(prompt_length, length, captures, graph_delta=expected + 1),
            )
    with pytest.raises(ValueError, match="Unexpected capture count"):
        pc.check_dispatch("control-1", config, dispatch_record(513, 8, [0.1, 0.2, 0.3], graph_delta=6))
    # Existing short-request handling still accepts fresh warmup without capture,
    # and also a replay-only request after a graph was already captured.
    pc.check_dispatch("control-1", config, dispatch_record(4, 2, [], graph_delta=0))
    pc.check_dispatch("control-1", config, dispatch_record(4, 2, [], graph_delta=1))
    with pytest.raises(ValueError, match="Wrong graph replay delta"):
        pc.check_dispatch("control-1", config, dispatch_record(4, 2, [], graph_delta=2))


def test_make_arm_and_review_cover_tail_chunk_dispatch(tmp_path):
    arms = build(tmp_path)
    for arm in pc.ARMS:
        for case in ("p513", "p2049"):
            record = arms[arm]["parity"]["boundary"][case]
            delta = (
                record["dispatch"]["after"]["graph_replays"] - record["dispatch"]["before"]["graph_replays"]
            )
            assert delta == 8
            first = arms[arm]["timing"][case]["first"]
            first_delta = (
                first["dispatch"]["after"]["graph_replays"] - first["dispatch"]["before"]["graph_replays"]
            )
            assert first_delta == 7 and len(first["captures"]) == 2
            for trial in arms[arm]["timing"][case]["warm"]:
                warm_delta = (
                    trial["dispatch"]["after"]["graph_replays"] - trial["dispatch"]["before"]["graph_replays"]
                )
                assert warm_delta == 8 and trial["captures"] == []
    write(tmp_path, arms)
    assert pc.review(tmp_path)["action"] == "accept"
