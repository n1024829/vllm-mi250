"""Selector, memory-cost and offline review contracts for M2.62."""

import json
import os
import subprocess
import sys

import pytest

from scripts import nano_vocab_head as runner
from vllm_cdna2.io import digest, save
from vllm_cdna2.models.mistral5_nano import vocab_head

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
BASE_METRICS = {
    "off": {
        "decode_tps": [10.0, 11.0, 12.0],
        "ttft": [1.0, 1.1, 1.2],
        "prompt_tps": [100.0, 101.0, 102.0],
        "elapsed": [2.0, 2.1, 2.2],
    },
    "cached_fp32": {
        "decode_tps": [14.0, 15.0, 16.0],
        "ttft": [0.8, 0.9, 1.0],
        "prompt_tps": [120.0, 121.0, 122.0],
        "elapsed": [1.5, 1.6, 1.7],
    },
}


def token_digest(case):
    return digest(["tokens", case])


def make_arm(arm, *, metrics=None):
    mode = runner.arm_mode(arm)
    metrics = metrics or BASE_METRICS
    peak = 1000 + runner.CACHE_BYTES if mode == "cached_fp32" else 1000
    short_requests = [
        {"case": case, "length": 8, "digest": token_digest(case), "finish": "length"} for case in runner.CASES
    ]
    long_passes = []
    for rep in (1, 2):
        requests = [
            {"case": case, "length": 64, "digest": token_digest(case), "finish": "length"}
            for case in runner.CASES
        ]
        long_passes.append(
            {
                "pass": rep,
                "cap": 64,
                "errors": dict(ERRORS),
                "prefix_errors": dict(PREFIX_ERRORS),
                "max_error": max(max(ERRORS.values()), max(PREFIX_ERRORS.values())),
                "signature": digest(["long", arm]),
                "digests": {case: token_digest(case) for case in runner.CASES},
                "finishes": dict.fromkeys(runner.CASES, "length"),
                "lengths": dict.fromkeys(runner.CASES, 64),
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
            "digests": {case: token_digest(case) for case in runner.CASES},
            "finishes": dict.fromkeys(runner.CASES, "length"),
            "lengths": dict.fromkeys(runner.CASES, 8),
            "requests": short_requests,
        },
        "long": long_passes,
        "signature": digest(["long", arm]),
        "repeatable": True,
        "clear_count": 15,
        "max_error": max(short_max, long_passes[0]["max_error"]),
    }
    side = metrics[mode]
    timing = {"english": [], "code": [], "clear_count": 6}
    for name in runner.TIMED:
        for index in range(runner.TRIALS):
            row = {
                "trial": index,
                "digest": token_digest(name),
                "length": 64,
                "finish": "length",
            }
            row.update({key: values[index] for key, values in side.items()})
            timing[name].append(row)
    return {
        "arm": arm,
        "stage": "complete",
        "status": "complete",
        "manifest": "1" * 64,
        "identity": IDENTITY,
        "flags": runner.expected_flags(arm),
        "wheel": dict(WHEEL),
        "checkpoint": dict(CHECKPOINT),
        "hardware": dict(HARDWARE),
        "compiler": dict(COMPILER),
        "clears": [72] * 21,
        "clear_count": 21,
        "peak_bytes": peak,
        "parity": parity,
        "timing": timing,
        "head": runner.expected_head(arm),
    }


def build(root, *, metrics=None):
    arms = {arm: make_arm(arm, metrics=metrics) for arm in runner.ARMS}
    write(root, arms)
    return arms


def write(root, arms):
    for arm, row in arms.items():
        save(root / f"{arm}.json", row)


def test_selector_defaults_values_and_memory_cost(monkeypatch):
    monkeypatch.delenv(vocab_head.FLAG, raising=False)
    assert vocab_head.options() == vocab_head.OFF
    assert vocab_head.MODES == (vocab_head.OFF, vocab_head.CACHED_FP32, vocab_head.MTP_PREFIX_FP32)
    assert not hasattr(vocab_head, "TILED_BF16")
    assert not hasattr(vocab_head, "tiled_reference")
    for mode in vocab_head.MODES:
        monkeypatch.setenv(vocab_head.FLAG, mode)
        assert vocab_head.options() == mode
    for bad in (
        "mtp_cached_fp32",
        "",
        "1",
        "0",
        "cached",
        "tiled",
        "tiled_bf16",
        "Off",
        " cached_fp32",
        "both",
    ):
        monkeypatch.setenv(vocab_head.FLAG, bad)
        with pytest.raises(ValueError, match=vocab_head.FLAG):
            vocab_head.options()
    assert vocab_head.PUBLISHER_CACHE_BYTES == 3_221_225_472
    assert vocab_head.cache_bytes((262144, 3072)) == vocab_head.PUBLISHER_CACHE_BYTES
    assert vocab_head.total_bytes((262144, 3072)) == 4_831_838_208
    for shape in ((), (1,), (1, 2, 3), (0, 4), (4, -1), (True, 4), (4.0, 5)):
        with pytest.raises(ValueError):
            vocab_head.cache_bytes(shape)
    for mode in ("unknown", "tiled_bf16", None, 1):
        with pytest.raises(ValueError):
            vocab_head.check_mode(mode)
    assert vocab_head.check_mode(vocab_head.CACHED_FP32) == vocab_head.CACHED_FP32


def test_selector_and_review_imports_stay_light():
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    code = (
        "import sys\n"
        "from vllm_cdna2.models.mistral5_nano import vocab_head\n"
        "from scripts import nano_vocab_head as runner\n"
        "assert vocab_head.options() == 'off'\n"
        "assert vocab_head.MODES == ('off', 'cached_fp32', 'mtp_prefix_fp32')\n"
        "assert not {'torch', 'triton', 'vllm',\n"
        "    'vllm_cdna2.models.mistral5_nano.vocab_head_kernel'}.intersection(sys.modules)\n"
    )
    env = {**os.environ}
    env.pop(vocab_head.FLAG, None)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [root, env.get("PYTHONPATH")]))
    subprocess.run([sys.executable, "-c", code], env=env, timeout=60, check=True)


def test_arm_modes_flags_and_head_expectations():
    assert runner.MODES == ("off", "cached_fp32")
    assert runner.CANDIDATES == ("cached_fp32",)
    assert [runner.arm_mode(arm) for arm in runner.ARMS] == [
        "off",
        "cached_fp32",
        "cached_fp32",
        "off",
    ]
    assert runner.expected_flags("cached-1")[vocab_head.FLAG] == "cached_fp32"
    assert runner.expected_flags("cached-2")[vocab_head.FLAG] == "cached_fp32"
    assert runner.expected_head("off-1")["kernel_loaded"] is False
    assert runner.expected_head("cached-1")["cache_bytes"] == vocab_head.PUBLISHER_CACHE_BYTES
    assert runner.expected_head("cached-1")["persistent_excluded"] is True
    assert runner.expected_head("cached-1")["kernel_loaded"] is False
    for arm in runner.ARMS:
        flags = runner.expected_flags(arm)
        assert set(flags) == {
            "VLLM_CDNA2_NANO_4K",
            "VLLM_CDNA2_NANO_GRAPH_4K",
            "VLLM_CDNA2_NANO_PREFILL_4K",
            vocab_head.FLAG,
            *runner.CONTROL_FLAGS,
        }
        assert all(flags[name] == "0" for name in runner.CONTROL_FLAGS)
    for arm in ("other-1", "tiled-1", "tiled-2"):
        with pytest.raises(ValueError, match="Unknown arm"):
            runner.arm_mode(arm)
        with pytest.raises(ValueError, match="Unknown arm"):
            runner.expected_flags(arm)
        with pytest.raises(ValueError, match="Unknown arm"):
            runner.expected_head(arm)


def test_review_accepts_paired_improvement_for_cached(tmp_path):
    build(tmp_path)
    report = runner.review(tmp_path)
    assert report["action"] == "accept"
    assert report["decisions"] == {"cached_fp32": "accept"}
    assert [order["candidate"] for order in report["orders"]] == ["cached_fp32", "cached_fp32"]
    assert [order["order"] for order in report["orders"]] == [
        ["off-1", "cached-1"],
        ["cached-2", "off-2"],
    ]
    for order in report["orders"]:
        for name in runner.TIMED:
            prompt = order["prompts"][name]
            assert prompt["off"]["decode_tps"] == {"median": 11.0, "minimum": 10.0, "maximum": 12.0}
            assert prompt["candidate"]["decode_tps"]["median"] > 11.0
            assert prompt["delta"]["ttft"] < 0
            assert prompt["speedup"]["decode_tps"] > 1
        assert order["peak_bytes"]["delta"] == vocab_head.PUBLISHER_CACHE_BYTES
        assert order["peak_bytes"]["ratio"] > 1
    assert report["summary"]["cached_head_bytes"] == vocab_head.PUBLISHER_CACHE_BYTES
    assert report["summary"]["parity_max_error"] == max(ERRORS.values())
    assert {warning["metric"] for warning in report["warnings"]} == {"peak_bytes"}
    assert all(warning["candidate"] == "cached_fp32" for warning in report["warnings"])


def test_review_retains_default_on_regressions_and_reports_warnings(tmp_path):
    metrics = {
        mode: {key: list(values) for key, values in item.items()} for mode, item in BASE_METRICS.items()
    }
    metrics["cached_fp32"]["ttft"] = [2.0, 2.1, 2.2]
    metrics["cached_fp32"]["prompt_tps"] = [50.0, 51.0, 52.0]
    metrics["cached_fp32"]["elapsed"] = [3.0, 3.1, 3.2]
    build(tmp_path, metrics=metrics)
    report = runner.review(tmp_path)
    assert report["decisions"]["cached_fp32"] == "accept"
    assert report["action"] == "accept"
    by_metric = {(warning["candidate"], warning["metric"]) for warning in report["warnings"]}
    assert {
        ("cached_fp32", metric) for metric in ("ttft", "prompt_tps", "elapsed", "peak_bytes")
    } <= by_metric

    other = tmp_path / "none"
    other.mkdir()
    metrics["cached_fp32"]["decode_tps"] = [8.0, 9.0, 10.0]
    build(other, metrics=metrics)
    report = runner.review(other)
    assert report["action"] == "retain-default"
    assert report["decisions"] == {"cached_fp32": "retain-default"}


@pytest.mark.parametrize(
    "mutate,match",
    [
        (lambda row, arm: row["parity"]["short"]["errors"].__setitem__("english", 0.1001), "bound"),
        (
            lambda row, arm: row["parity"]["long"][1].__setitem__("signature", digest(["changed"])),
            "Non-repeatable",
        ),
        (lambda row, arm: row["head"].__setitem__("cache_bytes", 1), "vocabulary head dispatch"),
        (lambda row, arm: row["flags"].__setitem__(vocab_head.FLAG, "off"), "Wrong flags"),
        (lambda row, arm: row["flags"].__setitem__("VLLM_CDNA2_NANO_FUSED_ROUTER", "1"), "Wrong flags"),
        (lambda row, arm: row["flags"].__setitem__("VLLM_CDNA2_NANO_MXFP4_STREAM", "1"), "Wrong flags"),
        (lambda row, arm: row["timing"]["code"][1].__setitem__("digest", "0" * 64), "Unmatched|drift"),
        (lambda row, arm: row["clears"].pop(), "clear"),
        (lambda row, arm: row["timing"]["english"].pop(), "Missing timed trials"),
        (lambda row, arm: row.__setitem__("identity", "9" * 64), "Mismatched identity"),
        (lambda row, arm: row["hardware"].__setitem__("device", "AMD Instinct MI250"), "Mismatched hardware"),
    ],
)
def test_review_rejects_tampering(tmp_path, mutate, match):
    arms = build(tmp_path)
    mutate(arms["cached-1"], "cached-1")
    write(tmp_path, arms)
    with pytest.raises(ValueError, match=match):
        runner.review(tmp_path)


def test_review_rejects_missing_duplicate_unknown_and_removed_tiled_arms(tmp_path):
    arms = build(tmp_path)
    (tmp_path / "cached-2.json").unlink()
    with pytest.raises(ValueError, match="Missing arm"):
        runner.review(tmp_path)

    arms = build(tmp_path)
    save(tmp_path / "duplicate.json", arms["off-1"])
    with pytest.raises(ValueError, match="Duplicate arm"):
        runner.review(tmp_path)
    (tmp_path / "duplicate.json").unlink()

    save(tmp_path / "unknown.json", {"arm": "other-1"})
    with pytest.raises(ValueError, match="Unknown arm"):
        runner.review(tmp_path)
    (tmp_path / "unknown.json").unlink()

    save(tmp_path / "tiled-2.json", {"arm": "tiled-2"})
    with pytest.raises(ValueError, match="Unknown arm"):
        runner.review(tmp_path)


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

    summary = runner.run("/model", kit, "1" * 64, out, launch=launch)
    assert calls == list(runner.ARMS)
    assert summary["status"] == "complete" and summary["order"] == list(runner.ARMS)
    assert summary["identity"] == digest(identity)
    assert summary["hardware"] == HARDWARE and summary["compiler"] == COMPILER
    assert runner.review(out)["action"] == "accept"

    failed = tmp_path / "failed"

    def stop(arm):
        raise RuntimeError(f"crash {arm}")

    with pytest.raises(RuntimeError, match="crash off-1"):
        runner.run("/model", kit, "1" * 64, failed, launch=stop)
    state = json.loads((failed / "summary.json").read_text())
    assert state["status"] == "failed"
    assert state["attempted_order"] == ["off-1"] and state["order"] == []


def test_arm_environment_preserves_slurm_visibility():
    from vllm_cdna2.models.mistral5_nano import run_4k

    source = {
        "PATH": "/bin",
        "ROCR_VISIBLE_DEVICES": "5",
        "VLLM_CDNA2_NANO_GRAPH_4K": "0",
        "VLLM_CDNA2_NANO_CONV_SILU": "1",
        "VLLM_CDNA2_NANO_FUSED_ROUTER": "1",
        "VLLM_CDNA2_NANO_MXFP4_STREAM": "1",
        "VLLM_CDNA2_NANO_MXFP4_FP16": "1",
        vocab_head.FLAG: "off",
        "VLLM_CDNA2_OTHER": "keep-out",
    }
    env = runner.arm_environment(source, "cached-1")
    assert env["ROCR_VISIBLE_DEVICES"] == "5"
    assert env["PATH"] == "/bin"
    for key, value in run_4k.ENV.items():
        if key != "ROCR_VISIBLE_DEVICES":
            assert env[key] == value
    assert env["VLLM_CDNA2_NANO_4K"] == "1"
    assert env["VLLM_CDNA2_NANO_GRAPH_4K"] == "1"
    assert env["VLLM_CDNA2_NANO_PREFILL_4K"] == "0"
    assert env[vocab_head.FLAG] == "cached_fp32"
    assert all(env[name] == "0" for name in runner.CONTROL_FLAGS)
    assert "VLLM_CDNA2_OTHER" not in env
    absent = runner.arm_environment({"PATH": "/bin"}, "off-2")
    assert absent["ROCR_VISIBLE_DEVICES"] == "0"
    assert absent[vocab_head.FLAG] == "off"
    assert all(absent[name] == "0" for name in runner.CONTROL_FLAGS)
    with pytest.raises(ValueError, match="Unknown arm"):
        runner.arm_environment({}, "bad-1")
    with pytest.raises(ValueError, match="Unknown arm"):
        runner.arm_environment({}, "tiled-1")


@pytest.mark.parametrize(
    "rows,kept", [(4097, 4096), (8192, 4096), (8193, 4096), (16384, 8192), (262144, 131072)]
)
def test_mtp_prefix_storage(rows, kept):
    assert vocab_head.prefix_rows(rows) == kept
    if rows == 262144:
        assert vocab_head.cache_bytes((kept, 3072)) == 1536 * 2**20


@pytest.mark.parametrize("rows", [0, 4096, True, 8192.0])
def test_mtp_prefix_requires_multiple_tiles(rows):
    with pytest.raises(ValueError, match="two Nano"):
        vocab_head.prefix_rows(rows)
