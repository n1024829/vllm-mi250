"""Offline review, tamper gates and controller checks for the Nano profiling runner."""

import hashlib
import json

import pytest

from scripts import nano_profiling as np
from vllm_cdna2.io import digest, save
from vllm_cdna2.models.mistral5_nano import performance, prefill_profile
from vllm_cdna2.models.mistral5_nano import timeline_profile as tp
from vllm_cdna2.models.mistral5_nano.nano_full import CASES

WHEEL = {"name": "vllm_cdna2-test.whl", "sha256": "b" * 64}
IDENTITY = {
    "revision": "rev",
    "plan": "a" * 64,
    "reference": performance.REFERENCE_SHA256,
    "prompts": digest({name: ids for name, (_, ids) in CASES.items()}),
    "files": {"shard": [1, 2, 3]},
}
IDENTITY_DIGEST = digest(IDENTITY)
HARDWARE = {
    "device": "AMD Instinct MI210",
    "arch": "gfx90a:sramecc+:xnack-",
    "count": 1,
    "torch": "2.13.0+rocm10.1.0",
    "hip": "7.16.26385",
    "vllm": "0.35.0+rocm101",
}
COMPILER = {"triton": "3.8.0", "triton_distribution": "3.8.0+git669b31ac.rocm10.1.0"}
CHECKPOINT = {
    "revision": IDENTITY["revision"],
    "plan": IDENTITY["plan"],
    "reference": IDENTITY["reference"],
    "prompts": IDENTITY["prompts"],
    "files": digest(IDENTITY["files"]),
}
ERRORS = {name: 0.01 * (index + 1) for index, name in enumerate(CASES)}
PREFIX_ERRORS = {name: 0.02 for name in CASES}


def fixtures():
    result = {}
    for case in np.WORKLOADS:
        info = dict(np.FIXTURE_INFO[case])
        if case in np.SHORT_CASES:
            prompt = CASES[np.SHORT_CASES[case]][1]
            prompt_digest = digest(prompt)
            prompt_length = len(prompt)
        elif case == "boundary-4088":
            prompt_digest = performance.BOUNDARY_INPUT
            prompt_length = 4088
        else:
            prompt_digest = "d" * 64
            prompt_length = 3968
            info["text_sha256"] = np.NATURAL_TEXT_SHA256
        result[case] = {"prompt_length": prompt_length, "prompt_digest": prompt_digest, **info}
    return result


def prefill_events(length):
    rows = []
    ts = 1.0
    for chunk, _size in enumerate(prefill_profile.chunks(length)):
        start = ts
        for index, phase in enumerate(prefill_profile.PHASES):
            a = start + index * 3
            rows.append(
                {
                    "ph": "X",
                    "cat": "user_annotation",
                    "name": prefill_profile.label(chunk, phase),
                    "tid": 7,
                    "ts": a,
                    "dur": 3.0 if phase != "target" else 15.0,
                }
            )
            rows.append(
                {
                    "ph": "X",
                    "cat": "user_annotation",
                    "name": tp.component_label("projections" if phase == "target" else "gdp"),
                    "tid": 7,
                    "ts": a + 0.1,
                    "dur": 1.0,
                }
            )
            corr = 100 * chunk + index
            rows.append(
                {
                    "ph": "X",
                    "cat": "hip_runtime",
                    "name": "launch",
                    "tid": 7,
                    "ts": a + 0.2,
                    "dur": 0.1,
                    "args": {"correlation": corr},
                }
            )
            rows.append(
                {
                    "ph": "X",
                    "cat": "kernel",
                    "name": "ordered_mv" if phase == "target" else f"k-{phase}",
                    "tid": 9,
                    "ts": a + 0.3,
                    "dur": 0.5,
                    "args": {"correlation": corr},
                }
            )
        ts = start + 16
    rows.append(
        {
            "ph": "X",
            "cat": "user_annotation",
            "name": tp.PREFILL_STEP_LABEL,
            "tid": 7,
            "ts": 0,
            "dur": ts,
        }
    )
    return rows


def decode_events(*, annotated):
    rows = [
        {"ph": "X", "cat": "user_annotation", "name": tp.STEP_LABEL, "tid": 1, "ts": 0, "dur": 100},
        {
            "ph": "X",
            "cat": "hip_runtime",
            "name": "launch",
            "tid": 1,
            "ts": 9,
            "dur": 1,
            "args": {"correlation": 1},
        },
        {
            "ph": "X",
            "cat": "hip_runtime",
            "name": "launch",
            "tid": 1,
            "ts": 39,
            "dur": 1,
            "args": {"correlation": 2},
        },
        {
            "ph": "X",
            "cat": "kernel",
            "name": "ordered_mv",
            "tid": 9,
            "ts": 10,
            "dur": 20,
            "args": {"correlation": 1},
        },
        {
            "ph": "X",
            "cat": "kernel",
            "name": "_expert_four",
            "tid": 9,
            "ts": 40,
            "dur": 10,
            "args": {"correlation": 2},
        },
    ]
    if annotated:
        rows.append(
            {
                "ph": "X",
                "cat": "user_annotation",
                "name": tp.component_label("projections"),
                "tid": 1,
                "ts": 5,
                "dur": 30,
            }
        )
        rows.append(
            {
                "ph": "X",
                "cat": "user_annotation",
                "name": tp.component_label("mxfp4_experts"),
                "tid": 1,
                "ts": 35,
                "dur": 20,
            }
        )
    return rows


def with_trace(summary, seed):
    payload = seed.encode()
    return {**summary, "trace_sha256": hashlib.sha256(payload).hexdigest(), "trace_bytes": 100 + len(seed)}


def profile_block(arm, case, fixture):
    length = fixture["prompt_length"]
    prefill = with_trace(
        tp.analyse_events(prefill_events(length), mode="prefill", length=length),
        f"{arm}-{case}-prefill",
    )
    first = with_trace(
        tp.analyse_events(decode_events(annotated=True), mode="capture", emit_sequence=True),
        f"{arm}-{case}-first",
    )
    mapping = first["kernel_mapping"]
    steady = with_trace(
        tp.analyse_events(
            decode_events(annotated=False),
            mode="decode",
            mapping=mapping,
            sequence=first["kernel_sequence"],
        ),
        f"{arm}-{case}-steady",
    )
    budget = min(16, tp.MAX_CONTEXT - length)
    decode = {
        "available": True,
        "diagnostic_only": True,
        "excluded_from_timing": True,
        "verified_decode_step": True,
        "profile_settings": {
            "prompt_length": length,
            "context_limit": tp.MAX_CONTEXT,
            "context_remaining": tp.MAX_CONTEXT - length,
            "requested_max_tokens": 16,
            "max_tokens": budget,
            "budget": budget,
            "ignore_eos": True,
            "scored": False,
            "stop_token_ids": [],
        },
        "progress": {
            "prefill_chunks": len(prefill_profile.chunks(length)),
            "prefill_tokens": 0,
            "tokens_generated": 4,
            "decode_tokens": 4,
            "steps": 4,
            "first_decode_step": 0,
            "steady_state_step": 2,
            "followup_step": 3,
        },
        "outcome": {
            "finished": False,
            "finish_reason": None,
            "aborted": True,
            "abort_steps": 0,
            "active_after_cleanup": False,
        },
        "graph_capture": {
            "captures": 2,
            "host_seconds": [0.01, 0.02],
            "total_ms": 30.0,
            "steps": [
                {
                    "step": 0,
                    "seconds": [0.01, 0.02],
                    "replay_delta": 1,
                    "body_calls": 1,
                    "token_progress": 1,
                }
            ],
        },
        "first_decode": first,
        "steady_state": steady,
        "verified_followup": True,
        "hardware_counters": dict(tp.HARDWARE_COUNTERS),
        "traffic_estimates": {
            "method": "shape-dtype-estimate",
            "measured_hardware_counters": False,
            "limits": tp.TRAFFIC_LIMITS,
        },
    }
    from vllm_cdna2.models.mistral5_nano import layout

    # Keep the test fast: derive the real shape-dtype estimates once per stage.
    if not hasattr(profile_block, "cache"):
        profile_block.cache = {}
    for stage, key, kwargs in (
        ("prefill", "prefix", {"emitted_tokens": 1}),
        ("decode", "decode", {"emitted_tokens": 1, "context_length": length + 1}),
    ):
        cache_key = (stage, length, json.dumps(kwargs, sort_keys=True))
        if cache_key not in profile_block.cache:
            profile_block.cache[cache_key] = tp.estimate_traffic(stage=stage, prompt_length=length, **kwargs)
        _ = layout
    traffic = {
        "prefix": profile_block.cache[("prefill", length, json.dumps({"emitted_tokens": 1}, sort_keys=True))],
        "decode": profile_block.cache[
            (
                "decode",
                length,
                json.dumps({"emitted_tokens": 1, "context_length": length + 1}, sort_keys=True),
            )
        ],
    }
    return {"prefill": prefill, "decode": decode, "traffic_estimates": traffic}


def make_arm(arm, *, name_digest=None):
    fixtures_def = fixtures()
    config = np.arm_config(arm)
    candidate = arm.startswith("candidate")
    graph_replays = 0
    prefill_count = 0
    warmups = 0
    captures_log = []

    def snap():
        fusion = None
        if candidate:
            fusion = {
                "conv": True,
                "rms": True,
                "expected": {"conv": 32, "rms": 32},
                "warmups": warmups,
                "captures": warmups,
                "replays": graph_replays,
                "calls": {"conv": 32, "rms": 32} if warmups else {"conv": 0, "rms": 0},
                "active": False,
                "failed": False,
            }
        return {
            "graph_replays": graph_replays,
            "graph_failed": False,
            "prefill_count": prefill_count,
            "fusion": fusion,
            "index": "scalar",
            "experiments": None,
        }

    initial = snap()

    def record(case, prompt_length, length, token_digest_value, captures, **extra):
        nonlocal graph_replays, prefill_count, warmups
        before = snap()
        captures = list(captures)
        captures_log.extend(captures)
        if captures:
            warmups += 1
        graph_replays += np.expected_graph_replay_delta(prompt_length, length, captures)
        prefill_count += np.expected_prefill_delta(prompt_length)
        after = snap()
        item = {
            "case": case,
            "prompt_length": prompt_length,
            "length": length,
            "finish": "length",
            "digest": token_digest_value,
            "captures": captures,
            "dispatch": {"before": before, "after": after},
            "profiled": False,
        }
        item.update(extra)
        return item

    short_requests = []
    for name, (_, prompt) in CASES.items():
        captures = [0.1, 0.2] if name == "english" else []
        short_requests.append(
            record(
                name,
                len(prompt),
                8,
                digest(["tokens", name]),
                captures,
                phase="parity-short",
                prompt_digest=digest(prompt),
            )
        )
    long_passes = []
    for rep in (1, 2):
        requests = []
        for name, (_, prompt) in CASES.items():
            requests.append(
                record(
                    name,
                    len(prompt),
                    64,
                    digest(["tokens", name]),
                    [],
                    phase="parity-long",
                    prompt_digest=digest(prompt),
                )
            )
        long_passes.append(
            {
                "pass": rep,
                "cap": 64,
                "errors": dict(ERRORS),
                "prefix_errors": dict(PREFIX_ERRORS),
                "max_error": max(max(ERRORS.values()), max(PREFIX_ERRORS.values())),
                "signature": digest(["long", "same"]),
                "digests": {name: digest(["tokens", name]) for name in CASES},
                "finishes": dict.fromkeys(CASES, "length"),
                "lengths": dict.fromkeys(CASES, 64),
                "requests": requests,
            }
        )
    short_max = max(ERRORS.values())
    parity = {
        "tokenizer": "e" * 64,
        "inputs": digest({name: ids for name, (_, ids) in CASES.items()}),
        "reference": performance.REFERENCE_SHA256,
        "short": {
            "cap": 8,
            "errors": dict(ERRORS),
            "max_error": short_max,
            "signature": digest(["short", "same"]),
            "digests": {name: digest(["tokens", name]) for name in CASES},
            "finishes": dict.fromkeys(CASES, "length"),
            "lengths": dict.fromkeys(CASES, 8),
            "requests": short_requests,
        },
        "long": long_passes,
        "signature": digest(["long", "same"]),
        "repeatable": True,
        "clear_count": np.PARITY_CLEARS,
        "max_error": max(short_max, long_passes[0]["max_error"]),
        "fixtures": {},
    }
    for case in np.WORKLOADS:
        fixture = fixtures_def[case]
        length = fixture["cap"]
        info = np.FIXTURE_INFO[case]
        if case in np.SHORT_CASES:
            token_digest_value = digest(["tokens", np.SHORT_CASES[case]])
        elif case == "boundary-4088":
            token_digest_value = performance.BOUNDARY_OUTPUT
        else:
            token_digest_value = digest(["tokens", case])
        prefix_tokens = [100, 101]
        scores = [-0.1 - 0.001 * index for index in range(length)]
        captures = [0.1] if case == "boundary-4088" else []
        parity["fixtures"][case] = record(
            case,
            fixture["prompt_length"],
            length,
            token_digest_value,
            captures,
            phase="parity-fixture",
            prompt_digest=fixture["prompt_digest"],
            cap=info["cap"],
            ignore_eos=info["ignore_eos"],
            scores=scores,
            prefix_tokens=prefix_tokens,
            first_decode=digest([prefix_tokens, scores[:2]]),
        )

    timing = {"clear_count": np.TIMING_CLEARS, "warmups": {}, "cases": {}}
    factor = 1.2 if candidate else 1.0
    for case in np.WORKLOADS:
        fixture = fixtures_def[case]
        info = np.FIXTURE_INFO[case]
        reference = parity["fixtures"][case]
        warmup = record(
            case,
            fixture["prompt_length"],
            info["cap"],
            reference["digest"],
            [0.1, 0.2],
            phase="timing-warmup",
            prompt_digest=fixture["prompt_digest"],
            cap=info["cap"],
            ignore_eos=info["ignore_eos"],
            scores=list(reference["scores"]),
            prefix_tokens=list(reference["prefix_tokens"]),
            first_decode=reference["first_decode"],
        )
        timing["warmups"][case] = warmup
        trials = []
        for index in range(np.TRIALS):
            ttft = 1.0
            elapsed = 2.0
            decode_tps = 10.0 * factor + index * 0.01
            last_token_time = ttft + (info["cap"] - 1) / decode_tps
            trials.append(
                record(
                    case,
                    fixture["prompt_length"],
                    info["cap"],
                    reference["digest"],
                    [],
                    phase="timing",
                    trial=index,
                    prompt_digest=fixture["prompt_digest"],
                    ttft=ttft,
                    prompt_tps=fixture["prompt_length"] / ttft,
                    decode_tps=decode_tps,
                    elapsed=elapsed,
                    output_tps=info["cap"] / elapsed,
                    last_token_time=last_token_time,
                    peak_bytes=1000 + (10 if candidate else 0),
                )
            )
        timing["cases"][case] = trials
    final = snap()
    sequence = short_requests + [r for p in long_passes for r in p["requests"]]
    sequence += [parity["fixtures"][case] for case in np.WORKLOADS]
    for case in np.WORKLOADS:
        sequence.append(timing["warmups"][case])
        sequence.extend(timing["cases"][case])
    assert len(sequence) == np.CLEARS
    profiles = {case: profile_block(arm, case, fixtures_def[case]) for case in np.WORKLOADS}
    row = {
        "arm": arm,
        "config": config,
        "stage": "complete",
        "status": "complete",
        "manifest": name_digest or "1" * 64,
        "identity": IDENTITY_DIGEST,
        "flags": np.expected_flags(arm),
        "wheel": dict(WHEEL),
        "checkpoint": dict(CHECKPOINT),
        "hardware": dict(HARDWARE),
        "compiler": dict(COMPILER),
        "settings": {
            **{
                k: v
                for k, v in __import__("vllm_cdna2.models.mistral5_nano.qualification", fromlist=["settings"])
                .settings("/model", 0)
                .items()
            },
            "model": "/model",
        },
        "tokenizer": "e" * 64,
        "inputs": parity["inputs"],
        "reference": parity["reference"],
        "fixtures": fixtures_def,
        "initial": initial,
        "clears": [72] * np.CLEARS,
        "clear_count": np.CLEARS,
        "profile_clears": [72] * (2 * len(np.WORKLOADS)),
        "capture_seconds": captures_log,
        "peak_bytes": max(trial["peak_bytes"] for trials in timing["cases"].values() for trial in trials),
        "parity": parity,
        "timing": timing,
        "dispatch": {
            "requests": len(sequence),
            "parity_requests": np.PARITY_CLEARS,
            "timing_requests": np.TIMING_CLEARS,
            "graph_replays": final["graph_replays"],
            "prefill_count": final["prefill_count"],
            "fusion": candidate,
            "receipt": final["fusion"],
            "captures": len(captures_log),
            "expected_prefill_count": sum(np.expected_prefill_delta(r["prompt_length"]) for r in sequence),
        },
        "profiles": profiles,
    }
    return row


def campaign(root):
    fixtures_def = fixtures()
    for arm in np.ARMS:
        row = make_arm(arm)
        row["fixtures"] = fixtures_def
        save(root / f"{arm}.json", row)
    save(root / "identity.json", IDENTITY)
    summary = {
        "status": "complete",
        "arms": list(np.ARMS),
        "planned_order": list(np.ARMS),
        "attempted_order": list(np.ARMS),
        "order": list(np.ARMS),
        "manifest": "1" * 64,
        "identity": IDENTITY_DIGEST,
        "wheel": dict(WHEEL),
        "checkpoint": dict(CHECKPOINT),
        "hardware": dict(HARDWARE),
        "compiler": dict(COMPILER),
    }
    save(root / "summary.json", summary)


def test_review_accepts_complete_synthetic_comparison(tmp_path):
    campaign(tmp_path)
    report = np.review(tmp_path)
    assert report["action"] == "report-only"
    assert report["summary"]["serving_default_changed"] is False
    assert report["summary"]["c4"]["status"] == "pending"
    assert set(report["summary"]["rankings"]) == set(np.ARMS)
    assert set(report["summary"]["rankings"]["control-1"]) == set(np.WORKLOADS)
    assert report["summary"]["rankings"]["control-1"]["short-english"]["steady_state"]
    assert all(
        order["workloads"][case]["candidate"]["decode_tps"]["median"]
        > order["workloads"][case]["control"]["decode_tps"]["median"]
        for order in report["orders"]
        for case in np.WORKLOADS
    )
    assert report["summary"]["parity_max_error"] == max(max(ERRORS.values()), max(PREFIX_ERRORS.values()))


def test_review_rejects_missing_duplicate_unknown_and_summary_tamper(tmp_path):
    campaign(tmp_path)
    (tmp_path / "candidate-2.json").unlink()
    with pytest.raises(ValueError, match="Missing arm"):
        np.review(tmp_path)

    root = tmp_path / "dup"
    root.mkdir()
    campaign(root)
    save(root / "other.json", make_arm("control-1"))
    with pytest.raises(ValueError, match="Duplicate arm|Wrong arm file"):
        np.review(root)

    root = tmp_path / "summary"
    root.mkdir()
    campaign(root)
    summary = json.loads((root / "summary.json").read_text())
    summary["status"] = "failed"
    save(root / "summary.json", summary)
    with pytest.raises(ValueError, match="Incomplete campaign summary"):
        np.review(root)


@pytest.mark.parametrize(
    "field,value,match",
    [
        ("manifest", "2" * 64, "(?i)Summary manifest|Mismatched manifest|Changed manifest"),
        ("wheel", {"name": "other.whl", "sha256": "9" * 64}, "(?i)Mismatched wheel|Summary wheel"),
        (
            "checkpoint",
            {**CHECKPOINT, "revision": "other"},
            "(?i)Mismatched checkpoint|Summary checkpoint|Checkpoint identity",
        ),
        (
            "hardware",
            {**HARDWARE, "arch": "gfx942"},
            "(?i)expected one mi210|Mismatched hardware|Summary hardware",
        ),
        ("compiler", {**COMPILER, "triton": "0.0"}, "(?i)Mismatched compiler|Summary compiler"),
    ],
)
def test_review_rejects_identity_hardware_and_build_mismatch(tmp_path, field, value, match):
    campaign(tmp_path)
    row = json.loads((tmp_path / "candidate-1.json").read_text())
    row[field] = value
    save(tmp_path / "candidate-1.json", row)
    with pytest.raises(ValueError, match=match):
        np.review(tmp_path)


def test_only_pinned_offline_arms_can_omit_prefill_kernel(tmp_path, monkeypatch):
    campaign(tmp_path)
    rows = []
    for arm in np.ARMS:
        path = tmp_path / f"{arm}.json"
        row = json.loads(path.read_text())
        assert row["flags"].pop(np.PREFILL_KERNEL) == "off"
        rows.append(row)
        save(path, row)
    with pytest.raises(ValueError, match="Wrong flags"):
        np.review(tmp_path)

    monkeypatch.setattr(np, "ARMS_12505", digest(rows))
    assert np.review(tmp_path)["action"] == "report-only"
    rows[-1]["flags"][np.PREFILL_KERNEL] = "off"
    save(path, rows[-1])
    with pytest.raises(ValueError, match="Wrong flags"):
        np.review(tmp_path)


def test_review_rejects_wrong_flags_and_settings(tmp_path):
    campaign(tmp_path)
    row = json.loads((tmp_path / "control-1.json").read_text())
    row["flags"]["VLLM_CDNA2_NANO_CONV_SILU"] = "1"
    save(tmp_path / "control-1.json", row)
    with pytest.raises(ValueError, match="Wrong flags"):
        np.review(tmp_path)

    root = tmp_path / "settings"
    root.mkdir()
    campaign(root)
    row = json.loads((root / "candidate-1.json").read_text())
    row["settings"]["enable_prefix_caching"] = True
    save(root / "candidate-1.json", row)
    with pytest.raises(ValueError, match="settings|Wrong frozen"):
        np.review(root)


def test_review_rejects_parity_drift_and_output_tamper(tmp_path):
    campaign(tmp_path)
    row = json.loads((tmp_path / "candidate-1.json").read_text())
    row["parity"]["fixtures"]["boundary-4088"]["digest"] = "f" * 64
    save(tmp_path / "candidate-1.json", row)
    with pytest.raises(ValueError, match="boundary output drift"):
        np.review(tmp_path)

    root = tmp_path / "scores"
    root.mkdir()
    campaign(root)
    row = json.loads((root / "candidate-1.json").read_text())
    row["parity"]["fixtures"]["natural-3968"]["scores"][0] += 0.5
    save(root / "candidate-1.json", row)
    with pytest.raises(ValueError, match="first-decode|score drift|first_decode"):
        np.review(root)

    root = tmp_path / "timed"
    root.mkdir()
    campaign(root)
    row = json.loads((root / "candidate-1.json").read_text())
    row["timing"]["cases"]["short-code"][0]["digest"] = "e" * 64
    save(root / "candidate-1.json", row)
    with pytest.raises(ValueError, match="Timed output drift|timing"):
        np.review(root)

    root = tmp_path / "long"
    root.mkdir()
    campaign(root)
    row = json.loads((root / "candidate-1.json").read_text())
    row["parity"]["long"][1]["digests"]["english"] = "e" * 64
    save(root / "candidate-1.json", row)
    with pytest.raises(ValueError, match="Mismatched|Request digest|Non-repeatable"):
        np.review(root)


def test_review_rejects_dispatch_tamper(tmp_path):
    campaign(tmp_path)
    row = json.loads((tmp_path / "candidate-1.json").read_text())
    row["parity"]["short"]["requests"][0]["dispatch"]["after"]["fusion"]["calls"]["rms"] = 31
    save(tmp_path / "candidate-1.json", row)
    with pytest.raises(ValueError, match="fusion call|Wrong fusion|Incomplete fusion"):
        np.review(tmp_path)

    root = tmp_path / "control"
    root.mkdir()
    campaign(root)
    row = json.loads((root / "control-1.json").read_text())
    row["parity"]["short"]["requests"][0]["dispatch"]["after"]["fusion"] = row["parity"]["short"]["requests"][
        0
    ]["dispatch"]["before"]["fusion"]
    row["parity"]["short"]["requests"][0]["dispatch"]["after"]["fusion"] = {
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
    save(root / "control-1.json", row)
    with pytest.raises(ValueError, match="Control arm has fusion|Wrong fusion flags"):
        np.review(root)

    root = tmp_path / "replay"
    root.mkdir()
    campaign(root)
    row = json.loads((root / "candidate-1.json").read_text())
    row["parity"]["long"][0]["requests"][0]["dispatch"]["after"]["graph_replays"] += 1
    save(root / "candidate-1.json", row)
    with pytest.raises(ValueError, match="graph replay delta|Discontinuous|Fusion replays mismatch"):
        np.review(root)

    root = tmp_path / "prefill"
    root.mkdir()
    campaign(root)
    row = json.loads((root / "candidate-1.json").read_text())
    row["parity"]["fixtures"]["boundary-4088"]["dispatch"]["after"]["prefill_count"] -= 1
    save(root / "candidate-1.json", row)
    with pytest.raises(ValueError, match="prefill delta|Discontinuous"):
        np.review(root)


def test_review_rejects_bad_timing_and_memory(tmp_path):
    campaign(tmp_path)
    row = json.loads((tmp_path / "candidate-1.json").read_text())
    row["timing"]["cases"]["natural-3968"][0]["decode_tps"] = -1.0
    save(tmp_path / "candidate-1.json", row)
    with pytest.raises(ValueError, match="Invalid timing"):
        np.review(tmp_path)

    root = tmp_path / "peak"
    root.mkdir()
    campaign(root)
    row = json.loads((root / "control-1.json").read_text())
    row["peak_bytes"] += 1
    save(root / "control-1.json", row)
    with pytest.raises(ValueError, match="Peak memory mismatch"):
        np.review(root)

    root = tmp_path / "capture"
    root.mkdir()
    campaign(root)
    row = json.loads((root / "candidate-1.json").read_text())
    trial = row["timing"]["cases"]["short-english"][0]
    trial["captures"] = [0.1]
    save(root / "candidate-1.json", row)
    with pytest.raises(ValueError, match="Capture during warm timing|graph replay delta"):
        np.review(root)


def mutate_steady_profile(root, case):
    path = root / "control-1.json"
    arm = json.loads(path.read_text())
    summary = arm["profiles"]["short-english"]["decode"]["steady_state"]
    if case == "component":
        component = summary["components"]["conv_rms"]
        assert component["launches"] == 0
        component["busy_us"] = 10 * summary["host_step_us"]
    elif case == "units":
        summary["busy_ms"] += 1000
    elif case == "gap":
        summary["gaps_us"] += 1000
    elif case == "map":
        summary["kernel_mapping"] = {"unrelated_kernel": "projections"}
    elif case == "count":
        summary["kernel_count"] += 1
    else:
        raise AssertionError(case)
    path.write_text(json.dumps(arm))


@pytest.mark.parametrize(
    "case,match",
    [
        ("component", "zero-launch activity"),
        ("units", "Inconsistent profile busy_ms"),
        ("gap", "Inconsistent profile gaps_us"),
        ("map", "Steady-state kernel mapping mismatch"),
        ("count", "Component launch count mismatch"),
    ],
)
def test_review_rejects_inconsistent_profile_summary(tmp_path, case, match):
    campaign(tmp_path)
    mutate_steady_profile(tmp_path, case)
    with pytest.raises(ValueError, match=match):
        np.review(tmp_path)


def test_review_rejects_missing_or_unavailable_profiles(tmp_path):
    campaign(tmp_path)
    row = json.loads((tmp_path / "candidate-1.json").read_text())
    row["profiles"].pop("short-english")
    save(tmp_path / "candidate-1.json", row)
    with pytest.raises(ValueError, match="Missing profiles|Invalid profile block|set"):
        np.review(tmp_path)

    root = tmp_path / "unavailable"
    root.mkdir()
    campaign(root)
    row = json.loads((root / "control-1.json").read_text())
    row["profiles"]["short-code"]["prefill"] = {
        "available": False,
        "reason": "ValueError: Missing profiled output",
    }
    save(root / "control-1.json", row)
    with pytest.raises(ValueError, match="Profile unavailable|invalid profile"):
        np.review(root)

    root = tmp_path / "rehash"
    root.mkdir()
    campaign(root)
    row = json.loads((root / "candidate-1.json").read_text())
    row["profiles"]["natural-3968"]["decode"]["steady_state"]["trace_sha256"] = row["profiles"][
        "natural-3968"
    ]["decode"]["first_decode"]["trace_sha256"]
    save(root / "candidate-1.json", row)
    with pytest.raises(ValueError, match="Reused decode trace hash"):
        np.review(root)

    root = tmp_path / "mapping"
    root.mkdir()
    campaign(root)
    row = json.loads((root / "candidate-1.json").read_text())
    row["profiles"]["boundary-4088"]["decode"]["steady_state"]["kernel_mapping"] = {}
    save(root / "candidate-1.json", row)
    with pytest.raises(ValueError, match="mapping"):
        np.review(root)


def test_workload_fixtures_and_environment():
    from vllm_cdna2.models.mistral5_nano import run_4k

    for case in ("short-english", "short-code", "boundary-4088"):
        prompt, info = np.workload_prompt(case)
        assert len(prompt) == info["prompt_length"]
        assert info["prompt_digest"] == digest(prompt)

    class Tokenizer:
        def encode(self, text):
            return [1] + [100 + index % 17 for index in range(len(text))]

    prompt, info = np.workload_prompt("natural-3968", Tokenizer())
    assert len(prompt) == 3968 and info["text_sha256"] == np.NATURAL_TEXT_SHA256

    env = np.arm_environment(
        {"PATH": "/bin", "ROCR_VISIBLE_DEVICES": "3", "VLLM_CDNA2_NANO_CONV_SILU": "1"}, "control-2"
    )
    assert env["ROCR_VISIBLE_DEVICES"] == "3" and env["PATH"] == "/bin"
    for key, value in run_4k.ENV.items():
        if key != "ROCR_VISIBLE_DEVICES":
            assert env[key] == value
    assert env["VLLM_CDNA2_NANO_PREFILL_4K"] == "1"
    assert env["VLLM_CDNA2_NANO_CONV_SILU"] == "0"
    assert env["VLLM_CDNA2_NANO_GATED_RMS"] == "0"
    assert env["VLLM_CDNA2_NANO_FUSED_ROUTER"] == "0"
    assert env["VLLM_CDNA2_NANO_VOCAB_HEAD"] == "off"
    assert env["VLLM_CDNA2_NANO_FINALIST"] == "off"
    candidate = np.arm_environment(
        {"VLLM_CDNA2_NANO_VOCAB_HEAD": "cached_fp32", "VLLM_CDNA2_NANO_FINALIST": "c1"}, "candidate-1"
    )
    assert candidate["VLLM_CDNA2_NANO_CONV_SILU"] == "1"
    assert candidate["VLLM_CDNA2_NANO_GATED_RMS"] == "1"
    assert candidate["VLLM_CDNA2_NANO_VOCAB_HEAD"] == "off"
    assert candidate["VLLM_CDNA2_NANO_FINALIST"] == "off"
    for arm in np.ARMS:
        flags = np.expected_flags(arm)
        assert flags["VLLM_CDNA2_NANO_VOCAB_HEAD"] == "off"
        assert flags["VLLM_CDNA2_NANO_FINALIST"] == "off"
    with pytest.raises(ValueError, match="Removed Nano flag"):
        np.arm_environment({"VLLM_CDNA2_NANO_PREFILL_TILE": "32"}, "control-1")


def test_controller_run_and_failure(tmp_path, monkeypatch):
    from vllm_cdna2.models.mistral5_nano import qualification as q
    from vllm_cdna2.models.mistral5_nano import run_4k

    kit = tmp_path / "kit"
    kit.mkdir()
    (kit / "vllm_cdna2-test.whl").write_bytes(b"wheel")
    save(kit / "manifest.json", {"wheel": "vllm_cdna2-test.whl"})
    monkeypatch.setattr(run_4k, "verify", lambda *args: None)
    monkeypatch.setattr(q, "inputs", lambda *args, **kwargs: ({}, {}, IDENTITY))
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

    summary = np.run("/model", kit, "1" * 64, out, launch=launch)
    assert calls == list(np.ARMS)
    assert summary["status"] == "complete" and summary["order"] == list(np.ARMS)
    assert np.review(out)["action"] == "report-only"

    failed = tmp_path / "failed"

    def stop(arm):
        raise RuntimeError(f"crash {arm}")

    with pytest.raises(RuntimeError, match="crash control-1"):
        np.run("/model", kit, "1" * 64, failed, launch=stop)
    state = json.loads((failed / "summary.json").read_text())
    assert state["status"] == "failed" and state["attempted_order"] == ["control-1"] and state["order"] == []


def test_review_first_decode_tolerance_prefix_and_drift(tmp_path):
    campaign(tmp_path)
    path = tmp_path / "candidate-1.json"
    row = json.loads(path.read_text())
    record = row["parity"]["fixtures"]["natural-3968"]
    record["scores"] = [value + 0.05 for value in record["scores"]]
    record["first_decode"] = digest([record["prefix_tokens"], record["scores"][:2]])
    save(path, row)
    control = json.loads((tmp_path / "control-1.json").read_text())
    assert control["parity"]["fixtures"]["natural-3968"]["first_decode"] != record["first_decode"]
    report = np.review(tmp_path)
    assert report["action"] == "report-only"

    root = tmp_path / "drift"
    root.mkdir()
    campaign(root)
    path = root / "candidate-1.json"
    row = json.loads(path.read_text())
    record = row["parity"]["fixtures"]["natural-3968"]
    record["scores"][0] += 0.5
    record["first_decode"] = digest([record["prefix_tokens"], record["scores"][:2]])
    save(path, row)
    with pytest.raises(ValueError, match="score drift"):
        np.review(root)

    root = tmp_path / "prefix"
    root.mkdir()
    campaign(root)
    path = root / "candidate-1.json"
    row = json.loads(path.read_text())
    record = row["parity"]["fixtures"]["natural-3968"]
    record["prefix_tokens"] = [999, 101]
    record["first_decode"] = digest([record["prefix_tokens"], record["scores"][:2]])
    save(path, row)
    with pytest.raises(ValueError, match="first tokens|prefix"):
        np.review(root)


@pytest.mark.parametrize(
    "mutate,match",
    [
        (
            lambda row: row["profiles"]["short-english"]["prefill"]["traffic_estimates"].__setitem__(
                "limits", "other"
            ),
            "traffic estimate limits",
        ),
        (
            lambda row: row["profiles"]["short-english"]["traffic_estimates"]["decode"].__setitem__(
                "limits", "other"
            ),
            "traffic estimate limits",
        ),
        (
            lambda row: row["profiles"]["short-english"]["decode"]["traffic_estimates"].__setitem__(
                "limits", "other"
            ),
            "traffic estimate limits",
        ),
        (
            lambda row: row["profiles"]["short-english"]["decode"]["traffic_estimates"].__setitem__(
                "measured_hardware_counters", True
            ),
            "traffic estimate",
        ),
        (
            lambda row: row["profiles"]["short-english"]["prefill"]["chunks"][0].__setitem__("rows", 1),
            "chunk rows",
        ),
        (
            lambda row: row["profiles"]["short-english"]["prefill"]["expected"]["chunks"].__setitem__(0, 1),
            "expected geometry",
        ),
    ],
)
def test_review_validates_traffic_limits_and_prefill_geometry(tmp_path, mutate, match):
    campaign(tmp_path)
    path = tmp_path / "control-1.json"
    row = json.loads(path.read_text())
    mutate(row)
    save(path, row)
    with pytest.raises(ValueError, match=match):
        np.review(tmp_path)


@pytest.mark.parametrize(
    "mutate,match",
    [
        (
            lambda decode: decode["profile_settings"].__setitem__("ignore_eos", False),
            "sampling settings",
        ),
        (
            lambda decode: decode["profile_settings"].__setitem__("max_tokens", 16),
            "sampling settings",
        ),
        (
            lambda decode: decode["progress"].__setitem__("decode_tokens", 2),
            "profile progress",
        ),
        (
            lambda decode: decode["progress"].__setitem__("followup_step", 2),
            "profile progress",
        ),
        (
            lambda decode: decode["outcome"].__setitem__("active_after_cleanup", True),
            "profile outcome",
        ),
        (
            lambda decode: decode["outcome"].update(finished=True, aborted=False),
            "finished decode profile outcome",
        ),
        (
            lambda decode: decode["graph_capture"]["steps"][0].__setitem__("replay_delta", 0),
            "graph capture evidence",
        ),
        (
            lambda decode: decode["graph_capture"]["steps"][0]["seconds"].pop(),
            "graph capture evidence",
        ),
        (
            lambda decode: decode["graph_capture"].__setitem__("total_ms", 31.0),
            "graph capture evidence",
        ),
    ],
)
def test_review_validates_decode_sampling_progress_outcome_and_capture(tmp_path, mutate, match):
    campaign(tmp_path)
    path = tmp_path / "control-1.json"
    row = json.loads(path.read_text())
    mutate(row["profiles"]["boundary-4088"]["decode"])
    save(path, row)
    with pytest.raises(ValueError, match=match):
        np.review(tmp_path)


class FakeResetGraph:
    def __init__(self, *, owner=None, failed=False, replay_count=9, after_invalidate=None):
        self.owner = owner
        self.failed = failed
        self.replay_count = replay_count
        self.invalidated = 0
        self.after_invalidate = after_invalidate

    def invalidate(self):
        self.invalidated += 1
        self.owner = None
        if self.after_invalidate is not None:
            self.after_invalidate(self)


def fresh_fusion_receipt():
    return {
        "conv": True,
        "rms": True,
        "expected": {"conv": 32, "rms": 32},
        "warmups": 0,
        "captures": 0,
        "replays": 0,
        "calls": {"conv": 0, "rms": 0},
        "active": False,
        "failed": False,
    }


def warmed_fusion_receipt():
    receipt = fresh_fusion_receipt()
    receipt.update(
        warmups=2,
        captures=2,
        replays=9,
        calls={"conv": 32, "rms": 32},
    )
    return receipt


def partial_warmed_fusion_receipt():
    receipt = fresh_fusion_receipt()
    receipt.update(
        warmups=1,
        captures=0,
        replays=0,
        calls={"conv": 32, "rms": 32},
    )
    return receipt


class FakeFusion:
    def __init__(self, state):
        self.state = state
        self.resets = 0

    def receipt(self):
        return {**self.state, "calls": dict(self.state["calls"])}

    def reset(self):
        self.resets += 1
        self.state = {
            **self.state,
            "warmups": 0,
            "captures": 0,
            "replays": 0,
            "calls": {"conv": 0, "rms": 0},
            "active": False,
            "failed": False,
        }
        return self


def test_reset_dispatch_state_resets_graph_and_prefill_only():
    from types import SimpleNamespace as NS

    graph = FakeResetGraph(owner=object(), replay_count=9)
    ordered = NS(prefill_count=40, experiments=None)
    target = NS(decode_graph=graph, model=NS(ordered=ordered))
    assert np.reset_dispatch_state(target) is graph
    assert graph.invalidated == 1 and graph.owner is None and graph.replay_count == 0
    assert graph.failed is False and ordered.prefill_count == 0
    assert np.snapshot(target)["graph_replays"] == 0
    assert np.snapshot(target)["prefill_count"] == 0
    assert not hasattr(ordered, "fusion")
    assert ordered.experiments is None


@pytest.mark.parametrize("mode", ["fresh", "warmed", "partial"])
def test_reset_dispatch_state_normalizes_fusion_receipt(mode):
    from types import SimpleNamespace as NS

    receipt = {
        "fresh": fresh_fusion_receipt,
        "warmed": warmed_fusion_receipt,
        "partial": partial_warmed_fusion_receipt,
    }[mode]()
    fusion = FakeFusion(receipt)
    graph = FakeResetGraph(owner=object(), replay_count=7)
    ordered = NS(prefill_count=32, experiments=None, fusion=fusion)
    target = NS(decode_graph=graph, model=NS(ordered=ordered))
    np.reset_dispatch_state(target)
    assert graph.owner is None and graph.replay_count == 0 and ordered.prefill_count == 0
    assert fusion.resets == 1
    assert fusion.receipt() == fresh_fusion_receipt()
    assert ordered.fusion is fusion
    snapshot = np.snapshot(target)
    assert snapshot["graph_replays"] == snapshot["prefill_count"] == 0
    assert snapshot["fusion"] == fresh_fusion_receipt()


@pytest.mark.parametrize(
    "case,match",
    [
        ("missing_graph", "Missing or failed decode graph"),
        ("failed_graph", "Missing or failed decode graph"),
        ("bad_graph_replays", "Invalid graph replay counter"),
        ("owner_after_invalidate", "did not reset cleanly"),
        ("failed_after_invalidate", "did not reset cleanly"),
        ("missing_prefill", "Invalid prefill counter"),
        ("bool_prefill", "Invalid prefill counter"),
        ("negative_prefill", "Invalid prefill counter"),
        ("experiments", "Experiment dispatch present"),
        ("active_fusion", "Fusion dispatch not idle"),
        ("failed_fusion", "Fusion dispatch failed"),
        ("bad_calls_key", "Invalid fusion calls"),
        ("bad_calls_range", "Invalid fusion calls"),
        ("bad_calls_negative", "Invalid fusion calls"),
        ("bad_warmups", "Invalid fusion warmups"),
        ("bad_captures", "Invalid fusion captures"),
        ("bad_replays", "Invalid fusion replays"),
        ("captures_exceed_warmups", "Inconsistent fusion warmup/capture counts"),
        ("zero_warmup_replays", "Inconsistent fusion receipt counters: replays"),
        ("zero_warmup_calls", "Inconsistent fusion receipt counters: calls"),
        ("zero_warmup_captures", "Inconsistent fusion warmup/capture counts"),
        ("captures_zero_replays", "Inconsistent fusion receipt counters: replays"),
        ("warmed_bad_calls", "Incomplete fusion call counts"),
        ("warmed_incomplete_calls", "Incomplete fusion call counts"),
        ("expected_mismatch", "Wrong fusion expected counts"),
        ("bad_expected", "Invalid fusion receipt"),
        ("control_counts", "Control arm has fusion counters"),
    ],
)
def test_reset_dispatch_state_fails_closed(case, match):
    from types import SimpleNamespace as NS

    ordered = NS(prefill_count=0, experiments=None)
    graph = FakeResetGraph()
    if case == "missing_graph":
        graph = None
    elif case == "failed_graph":
        graph.failed = True
    elif case == "bad_graph_replays":
        graph.replay_count = True
    elif case == "owner_after_invalidate":
        graph.after_invalidate = lambda g: setattr(g, "owner", object())
    elif case == "failed_after_invalidate":
        graph.after_invalidate = lambda g: setattr(g, "failed", True)
    elif case == "missing_prefill":
        del ordered.prefill_count
    elif case == "bool_prefill":
        ordered.prefill_count = True
    elif case == "negative_prefill":
        ordered.prefill_count = -1
    elif case == "experiments":
        ordered.experiments = object()
    elif case == "control_counts":
        ordered.conv_count = 0
    else:
        if case in ("active_fusion", "failed_fusion", "warmed_bad_calls", "warmed_incomplete_calls"):
            receipt = warmed_fusion_receipt()
        elif case in ("captures_zero_replays", "warmed_bad_calls", "warmed_incomplete_calls"):
            receipt = partial_warmed_fusion_receipt()
        elif case == "zero_warmup_captures":
            receipt = fresh_fusion_receipt()
        else:
            receipt = fresh_fusion_receipt()
        if case == "active_fusion":
            receipt["active"] = True
        elif case == "failed_fusion":
            receipt["failed"] = True
        elif case == "bad_calls_key":
            receipt["calls"] = {"conv": 0}
        elif case == "bad_calls_range":
            receipt["calls"] = {"conv": 33, "rms": 0}
        elif case == "bad_calls_negative":
            receipt["calls"] = {"conv": -1, "rms": 0}
        elif case == "bad_warmups":
            receipt["warmups"] = True
        elif case == "bad_captures":
            receipt["captures"] = -1
        elif case == "bad_replays":
            receipt["replays"] = "0"
        elif case == "captures_exceed_warmups":
            receipt = partial_warmed_fusion_receipt()
            receipt["warmups"] = 1
            receipt["captures"] = 2
        elif case == "zero_warmup_replays":
            receipt["replays"] = 1
        elif case == "zero_warmup_calls":
            receipt["calls"] = {"conv": 1, "rms": 0}
        elif case == "zero_warmup_captures":
            receipt["captures"] = 1
        elif case == "captures_zero_replays":
            receipt["replays"] = 1
        elif case == "warmed_bad_calls":
            receipt["calls"] = {"conv": 31, "rms": 32}
        elif case == "warmed_incomplete_calls":
            receipt = partial_warmed_fusion_receipt()
            receipt["calls"] = {"conv": 31, "rms": 32}
        elif case == "expected_mismatch":
            receipt["expected"] = {"conv": 31, "rms": 32}
        elif case == "bad_expected":
            del receipt["expected"]
        ordered.fusion = FakeFusion(receipt)
    target = NS(decode_graph=graph, model=NS(ordered=ordered))
    with pytest.raises(ValueError, match=match):
        np.reset_dispatch_state(target)


def test_reset_dispatch_state_rejects_changed_or_bad_reset_fusion_receipt():
    from types import SimpleNamespace as NS

    receipt = warmed_fusion_receipt()

    fusion = FakeFusion(receipt)
    graph = FakeResetGraph(
        owner=object(),
        after_invalidate=lambda _g: fusion.state.update(replays=fusion.state["replays"] + 1),
    )
    target = NS(
        decode_graph=graph,
        model=NS(ordered=NS(prefill_count=1, experiments=None, fusion=fusion)),
    )
    with pytest.raises(ValueError, match="Fusion dispatch changed during reset"):
        np.reset_dispatch_state(target)

    class BadResetFusion(FakeFusion):
        def reset(self):
            self.resets += 1
            self.state = {
                **self.state,
                "warmups": 1,
                "captures": 1,
                "replays": 0,
                "calls": {"conv": 32, "rms": 32},
            }
            return self

    target = NS(
        decode_graph=FakeResetGraph(),
        model=NS(ordered=NS(prefill_count=1, experiments=None, fusion=BadResetFusion(receipt))),
    )
    with pytest.raises(ValueError, match="Fusion dispatch not fresh"):
        np.reset_dispatch_state(target)

    class ChangedFlagsFusion(FakeFusion):
        def reset(self):
            self.resets += 1
            self.state = {
                **self.state,
                "rms": False,
                "expected": {"conv": 32, "rms": 0},
                "warmups": 0,
                "captures": 0,
                "replays": 0,
                "calls": {"conv": 0, "rms": 0},
            }
            return self

    target = NS(
        decode_graph=FakeResetGraph(),
        model=NS(ordered=NS(prefill_count=1, experiments=None, fusion=ChangedFlagsFusion(receipt))),
    )
    with pytest.raises(ValueError, match="Fusion flags changed during reset"):
        np.reset_dispatch_state(target)


def test_run_arm_resets_dispatch_state_before_initial_snapshot():
    import inspect

    source = inspect.getsource(np.run_arm)
    checked = source.index("_check_target(target, arm, config)")
    reset = source.index("reset_dispatch_state(target)")
    initial = source.index('report["initial"] = snapshot(target)')
    assert checked < reset < initial


def test_timing_clear_counts_include_untimed_warmups():
    assert np.TRIALS == 3
    assert np.TIMING_CLEARS == (np.TRIALS + 1) * len(np.WORKLOADS) == 16
    assert np.CLEARS == np.PARITY_CLEARS + np.TIMING_CLEARS == 35
    row = make_arm("control-1")
    timing = row["timing"]
    assert timing["clear_count"] == 16
    assert len(row["clears"]) == row["clear_count"] == np.CLEARS == 35
    assert set(timing["warmups"]) == set(np.WORKLOADS)
    assert row["dispatch"]["timing_requests"] == 16
    assert row["dispatch"]["requests"] == 35
    for case in np.WORKLOADS:
        warmup = timing["warmups"][case]
        assert warmup["phase"] == "timing-warmup" and warmup["profiled"] is False
        assert 1 <= len(warmup["captures"]) <= 2
        assert len(timing["cases"][case]) == 3
        assert all(trial["captures"] == [] for trial in timing["cases"][case])
    sequence = np.collect_requests(row, "control-1")
    assert len(sequence) == 35
    assert sequence[19]["phase"] == "timing-warmup"
    assert sequence[19]["case"] == np.WORKLOADS[0]


@pytest.mark.parametrize(
    "mutate,match",
    [
        (lambda warmup: warmup.__setitem__("phase", "timing"), "Wrong timing warmup phase"),
        (lambda warmup: warmup.__setitem__("profiled", True), "Profiled timing warmup"),
        (lambda warmup: warmup.__setitem__("captures", []), "Invalid timing warmup captures"),
        (lambda warmup: warmup.__setitem__("captures", [0.1, 0.2, 0.3]), "Invalid timing warmup captures"),
        (lambda warmup: warmup.__setitem__("captures", [0.0, 0.2]), "Invalid timing warmup captures"),
        (lambda warmup: warmup.__setitem__("digest", "e" * 64), "Timing warmup output drift"),
        (lambda warmup: warmup.__setitem__("scores", warmup["scores"][:-1]), "Invalid timing warmup scores"),
        (
            lambda warmup: warmup.__setitem__("scores", ["bad", *warmup["scores"][1:]]),
            "Invalid timing warmup scores",
        ),
        (lambda warmup: warmup.__setitem__("prefix_tokens", [999999, 101]), "Invalid timing warmup prefix"),
        (
            lambda warmup: warmup.__setitem__("first_decode", "f" * 64),
            "Wrong timing warmup first-decode digest",
        ),
        (lambda warmup: warmup.__setitem__("cap", 7), "Wrong timing warmup cap"),
        (lambda warmup: warmup.__setitem__("ignore_eos", True), "Wrong timing warmup stop mode"),
        (lambda warmup: warmup.__setitem__("prompt_digest", "e" * 64), "Wrong timing warmup prompt digest"),
        (lambda warmup: warmup.__setitem__("finish", "stop"), "Wrong timing warmup stop"),
    ],
)
def test_review_rejects_invalid_timing_warmup(tmp_path, mutate, match):
    campaign(tmp_path)
    path = tmp_path / "control-1.json"
    row = json.loads(path.read_text())
    mutate(row["timing"]["warmups"]["short-english"])
    save(path, row)
    with pytest.raises(ValueError, match=match):
        np.review(tmp_path)


def test_review_rejects_missing_timing_warmups_and_clear_count(tmp_path):
    campaign(tmp_path)
    path = tmp_path / "control-1.json"
    row = json.loads(path.read_text())
    row["timing"]["warmups"].pop("natural-3968")
    save(path, row)
    with pytest.raises(ValueError, match="Missing timing warmups|timing warmup"):
        np.review(tmp_path)

    root = tmp_path / "clears"
    root.mkdir()
    campaign(root)
    path = root / "control-1.json"
    row = json.loads(path.read_text())
    row["timing"]["clear_count"] = 12
    save(path, row)
    with pytest.raises(ValueError, match="Wrong timing clears"):
        np.review(root)


class FakeInvalidateGraph:
    def __init__(self, *, owner=object(), failed=False, replay_count=7, after_invalidate=None):
        self.owner = owner
        self.failed = failed
        self.replay_count = replay_count
        self.invalidated = 0
        self.after_invalidate = after_invalidate

    def invalidate(self):
        self.invalidated += 1
        self.owner = None
        if self.after_invalidate is not None:
            self.after_invalidate(self)


def test_invalidate_decode_graph_preserves_counters_and_fails_closed():
    from types import SimpleNamespace as NS

    receipt = fresh_fusion_receipt()
    receipt["warmups"] = receipt["captures"] = 2
    receipt["replays"] = 11
    receipt["calls"] = {"conv": 32, "rms": 32}

    class Fusion:
        def receipt(self):
            return dict(receipt)

    graph = FakeInvalidateGraph(owner=object(), replay_count=11)
    ordered = NS(prefill_count=40, experiments=None, fusion=Fusion())
    target = NS(decode_graph=graph, model=NS(ordered=ordered))
    assert np.invalidate_decode_graph(target) is graph
    assert graph.invalidated == 1 and graph.owner is None and graph.replay_count == 11
    assert ordered.prefill_count == 40
    assert ordered.fusion.receipt() == receipt

    cases = [
        (NS(decode_graph=None, model=NS(ordered=NS(experiments=None))), "Missing or failed decode graph"),
        (
            NS(
                decode_graph=FakeInvalidateGraph(failed=True),
                model=NS(ordered=NS(experiments=None)),
            ),
            "Missing or failed decode graph",
        ),
        (
            NS(
                decode_graph=FakeInvalidateGraph(after_invalidate=lambda g: setattr(g, "owner", object())),
                model=NS(ordered=NS(experiments=None)),
            ),
            "did not invalidate cleanly",
        ),
        (
            NS(
                decode_graph=FakeInvalidateGraph(after_invalidate=lambda g: setattr(g, "failed", True)),
                model=NS(ordered=NS(experiments=None)),
            ),
            "did not invalidate cleanly",
        ),
        (
            NS(
                decode_graph=FakeInvalidateGraph(after_invalidate=lambda g: setattr(g, "replay_count", 0)),
                model=NS(ordered=NS(experiments=None)),
            ),
            "did not invalidate cleanly",
        ),
        (
            NS(
                decode_graph=FakeInvalidateGraph(replay_count=True),
                model=NS(ordered=NS(experiments=None)),
            ),
            "Invalid graph replay counter",
        ),
        (
            NS(
                decode_graph=FakeInvalidateGraph(replay_count=-1),
                model=NS(ordered=NS(experiments=None)),
            ),
            "Invalid graph replay counter",
        ),
        (
            NS(
                decode_graph=FakeInvalidateGraph(),
                model=NS(ordered=NS(experiments=object(), fusion=None)),
            ),
            "Experiment dispatch present",
        ),
    ]
    for bad, match in cases:
        with pytest.raises(ValueError, match=match):
            np.invalidate_decode_graph(bad)

    changed = {"receipt": dict(receipt)}

    class ChangingFusion:
        def receipt(self):
            return dict(changed["receipt"])

    changed_graph = FakeInvalidateGraph(
        after_invalidate=lambda _g: changed["receipt"].__setitem__("replays", 99)
    )
    bad = NS(
        decode_graph=changed_graph,
        model=NS(ordered=NS(prefill_count=0, experiments=None, fusion=ChangingFusion())),
    )
    with pytest.raises(ValueError, match="Fusion dispatch changed during graph invalidation"):
        np.invalidate_decode_graph(bad)


def test_mock_campaign_fusion_baseline_and_warmup_invariants():
    row = make_arm("candidate-1")
    initial = row["initial"]
    assert initial["graph_replays"] == initial["prefill_count"] == 0
    assert initial["fusion"] == {
        **fresh_fusion_receipt(),
    }
    np.validate_snapshot(initial, "candidate-1", "candidate-1/initial")
    sequence = np.collect_requests(row, "candidate-1")
    assert len(sequence) == np.CLEARS == 35
    previous_warmups = 0
    for record in sequence:
        after = record["dispatch"]["after"]
        receipt = after["fusion"]
        assert receipt["replays"] == after["graph_replays"]
        assert receipt["warmups"] == receipt["captures"]
        if receipt["warmups"] == 0:
            assert receipt["calls"] == {"conv": 0, "rms": 0}
        else:
            assert receipt["calls"] == {"conv": 32, "rms": 32}
        if record["phase"] == "timing-warmup":
            assert receipt["warmups"] == previous_warmups + 1
            assert 1 <= len(record["captures"]) <= 2
        previous_warmups = receipt["warmups"]
    assert previous_warmups == 6


@pytest.mark.parametrize(
    "mutate,match",
    [
        (
            lambda decode: decode["first_decode"].pop("kernel_sequence"),
            "Missing ordered capture kernel sequence",
        ),
        (
            lambda decode: decode["steady_state"].__setitem__("sequence_aligned", False),
            "Unaligned steady-state kernel sequence",
        ),
        (
            lambda decode: decode["steady_state"].pop("sequence_aligned"),
            "Unaligned steady-state kernel sequence",
        ),
        (
            lambda decode: decode["steady_state"].__setitem__("mapping_source", "capture"),
            "Invalid sequence mapping source|Wrong steady-state mapping source",
        ),
        (
            lambda decode: decode["first_decode"]["kernel_sequence"][0].__setitem__(1, "other"),
            "Inconsistent kernel sequence counts",
        ),
        (
            lambda decode: decode["first_decode"]["kernel_sequence"][0].__setitem__(1, "bogus"),
            "Invalid kernel sequence entry",
        ),
    ],
)
def test_review_requires_aligned_decode_kernel_sequence(tmp_path, mutate, match):
    campaign(tmp_path)
    path = tmp_path / "control-1.json"
    row = json.loads(path.read_text())
    mutate(row["profiles"]["short-english"]["decode"])
    save(path, row)
    with pytest.raises(ValueError, match=match):
        np.review(tmp_path)


def test_review_rejects_replay_compute_digest_drift(tmp_path):
    campaign(tmp_path)
    path = tmp_path / "control-1.json"
    row = json.loads(path.read_text())
    row["profiles"]["short-code"]["decode"]["steady_state"]["compute_sequence_sha256"] = "0" * 64
    save(path, row)
    with pytest.raises(ValueError, match="Compute sequence mismatch"):
        np.review(tmp_path)
