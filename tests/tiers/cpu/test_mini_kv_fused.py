"""Ordinary Mini INT8 cache contracts without importing torch, vLLM or Triton."""
import ast
import json
import sys
from types import SimpleNamespace as NS

import pytest

from cdna2 import backend, stage
from cdna2.io import read
from cdna2.mini_kv import validate
from cdna2.models import MINI, ROOT, models
from cdna2.runtime import runtime
from scripts import mini_kv_plan as study
from scripts.mini_kv_layout import specs
from scripts.mini_kv_stage import adapt


def config():
    model = models()[MINI]["config"]
    text = NS(**model["text_config"], loop_share_cache=False, num_loop_passes=3,
              loop_core_layers=range(6, 18))
    return NS(model_config=NS(dtype="torch.bfloat16", hf_config=NS(
                  model_type=model["model_type"], text_config=text)),
              cache_config=NS(block_size=32, cache_dtype="auto"),
              parallel_config=NS(tensor_parallel_size=1, pipeline_parallel_size=1),
              scheduler_config=NS(), speculative_config=None)


def test_isolated_admission():
    validate(config(), "1")
    for enabled in ("0", None, True):
        with pytest.raises(ValueError):
            validate(config(), enabled)
    for field, value in (
            ("speculative_config", NS(method="dspark")), ("kv_transfer_config", NS()),
            ("cache_config.block_size", 64), ("cache_config.cache_dtype", "fp8"),
            ("cache_config.kv_cache_dtype_skip_layers", [5]), ("parallel_config.tensor_parallel_size", 2),
            ("parallel_config.decode_context_parallel_size", 2),
            ("scheduler_config.disable_hybrid_kv_cache_manager", True),
            ("model_config.hf_config.text_config.loop_share_cache", True),
            ("model_config.hf_config.text_config.head_dim", 64)):
        cfg = obj = config()
        *path, name = field.split(".")
        for part in path:
            obj = getattr(obj, part)
        setattr(obj, name, value)
        with pytest.raises(ValueError):
            validate(cfg, "1")


def test_staged_cache_contract(tmp_path, monkeypatch):
    stage.assemble(tmp_path, 2, "lut-32x128+lut-32x64", read(ROOT / "scripts/mini-mi210-linear.json"),
                   3, mini_parity=True)
    src = backend.read_tree(tmp_path)
    files = adapt(src, *((ROOT / "cdna2" / name).read_text(encoding="utf8") for name in ("cache.py", "mini.py")))
    changed = {name for name in src if src[name] != files["cdna2_inkling/" + name]}
    assert changed == {"attention.py", "sconv.py", "ops/attention.py", "ops/sconv.py"}
    assert "CDNA2_MINI_INT8_KV" in files["cdna2/mini.py"]
    assert "self.block_size = 8" in files["cdna2_inkling/sconv.py"]
    ns = {}
    exec(files["cdna2/cache.py"], ns)
    monkeypatch.setitem(sys.modules, "torch", NS(int8="int8"))
    monkeypatch.setitem(sys.modules, "vllm.v1.kv_cache_interface", NS(AttentionSpec=NS))
    managers = NS(FullAttentionManager=NS(layer_config=lambda spec: (spec, None)),
                  SlidingWindowManager=NS(layer_config=lambda spec, sliding_window: (spec, sliding_window)))
    monkeypatch.setitem(sys.modules, "vllm.v1.core.single_type_kv_cache_manager", managers)
    layout = specs("int8", "torch.bfloat16", "int8")
    assert len(layout) == 96
    for local in (True, False):
        for first in (True, False):
            layer = NS(num_kv_heads=8, head_dim=128, sliding_window=1024 if first or local else None)
            if first:
                layer.is_local = local
            spec, window = ns["get_kv_cache_config"](layer, config())
            expected = layout["local.0" if local else "full.0"].spec
            assert window == (1024 if local else None)
            assert (spec.block_size, spec.dtype) == (expected.block_size, expected.dtype)
            assert getattr(spec, "state_content_bytes", 512) == expected.state_content_size_bytes
    reader = ast.parse(files["cdna2_inkling/ops/attention.py"])
    assert sum(isinstance(n, ast.FunctionDef) and n.name == "_rel_attention_kernel" for n in reader.body) == 1


def test_paired_launch_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "prepare", lambda root: dict(control="a", int8="b"))
    for phase, budget in (("4k-eager", None), ("4k-graph", None), ("256k", 4096)):
        settings = study.plan(tmp_path, phase, budget)
        control, candidate = (settings["sites"][name] for name in ("control", "int8"))
        assert candidate["env"] == dict(control["env"], CDNA2_MINI_INT8_KV="1")
        assert "CDNA2_MINI_INT8_KV" not in control["env"]
        args = settings["argv"]
        assert "--speculative-config" not in args
        assert args[args.index("--block-size")+1] == "32"
        assert args[args.index("--max-num-seqs")+1] == "1"
        assert args[args.index("--max-num-batched-tokens")+1] == str(budget or 512)
        assert ("--enable-prefix-caching" in args) == (phase == "256k")
        if budget:
            assert args[args.index("--prefix-cache-retention-interval")+1] == "16384"
            assert args[args.index("--max-model-len")+1] == "262912"
        if phase != "4k-eager":
            assert json.loads(args[args.index("--compilation-config")+1])["cudagraph_capture_sizes"] == [1]
    for phase, budget in (("256k", None), ("256k", 512), ("256k", 2048.0), ("4k-eager", 4096), ("1m", 4096)):
        with pytest.raises(ValueError):
            study.plan(tmp_path, phase, budget)


def test_early_cache_comparison(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "prepare", lambda root: dict(control="a", int8="b"))
    screen = study.early_plan(tmp_path, 4096)
    assert screen["device_execution"] is False
    short, long = screen["phases"]
    assert [short["phase"], long["phase"]] == ["4k-graph", "256k"]
    assert short["fixed_prefixes"]["cases"] == 15
    assert short["fixed_prefixes"]["answer_tokens"] == 39
    assert long["requires"] == "4k_quality_pass"
    assert long["expected_branch_hits"] == long["history_tokens"] == 262144
    for phase in (short, long):
        assert phase["order"] == ["control", "int8"] and phase["timing"]["temperature"] == 1.0
        assert "--speculative-config" not in phase["argv"]
        assert phase["argv"][phase["argv"].index("--max-num-seqs")+1] == "1"
    assert screen["selection"]["default"] == "control"
    assert screen["selection"]["downstream_clients"] == [1, 4]
    assert screen["selection"]["require_quality"] == ["4k-graph", "256k"]
    with pytest.raises(ValueError, match="budget"):
        study.early_plan(tmp_path, 512)
    builds = iter([dict(control="a", int8="b"), dict(control="a", int8="c")])
    monkeypatch.setattr(study, "prepare", lambda root: next(builds))
    with pytest.raises(ValueError, match="Changed"):
        study.early_plan(tmp_path, 4096)


def test_reject_fallback_or_mixed_worker():
    formats = ["nvfp4"] * 20 + ["mxfp8"] * 4
    record = dict(site_sha256="a", model="cdna2.mini", experts="cdna2_inkling.moe", rank=0,
                  visits=[1]*6 + [3]*12 + [1]*6, loop_passes=3, method="none", formats=formats,
                  activation="nvfp4/mxfp8", mini_fusion=None, fusion_enabled=False, kv="bfloat16",
                  vllm=runtime()["vllm"])
    study.check_worker(record, "control", "a", formats)
    candidate = dict(record, site_sha256="b", kv="int8_full_bf16_sliding", kv_scale="fp32_per_token_head")
    study.check_worker(candidate, "int8", "b", formats)
    for change in (dict(kv="bfloat16"), dict(kv_scale=None), dict(site_sha256="a"), dict(visits=[1]*24),
                   dict(method="dspark"), dict(formats=[]), dict(fusion_enabled=True), dict(vllm="0")):
        with pytest.raises(ValueError):
            study.check_worker(dict(candidate, **change), "int8", "b", formats)
