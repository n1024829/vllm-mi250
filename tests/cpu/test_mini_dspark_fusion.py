"""Exercise Mini target initialisation and receipts without loading ROCm or vLLM."""

import sys
from importlib.util import module_from_spec, spec_from_file_location
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from vllm_cdna2.catalog import DATA
from vllm_cdna2.io import read
from vllm_cdna2.models.inkling2 import dspark
from vllm_cdna2.plugin import METHOD


@pytest.fixture
def mini_worker(monkeypatch, tmp_path):
    class Expert:
        def __init__(self):
            self.experts = NS(ep_size=1)
            self.gate = NS(weight=NS(device="cuda:0"))

    layers = [NS(mlp=Expert()) for _ in range(24)]

    class Target:
        def __init__(self, *, vllm_config, prefix):
            self.model = NS(layers=layers)
            self.text_config = vllm_config.model_config.hf_config.text_config

    table = Mock(return_value=object())
    ops = NS(__file__=__file__)
    install = Mock()
    modules = {
        "vllm_cdna2.models.inkling2.backend.loop": NS(Inkling2LoopForConditionalGeneration=Target),
        "vllm_cdna2.models.inkling2.backend.moe": NS(Cdna2MoE=Expert),
        "vllm_cdna2.models.inkling2.backend.ops": NS(cdna2=ops),
        "vllm_cdna2.models.inkling2_mini.fusion_ops": NS(activation_table=table, MiniFusion=install),
        "vllm.distributed": NS(get_tensor_model_parallel_rank=lambda: 0),
        "torch": NS(cuda=NS(get_device_name=lambda: "synthetic MI210")),
        "vllm_cdna2.models.inkling2.quant": NS(Inkling2QuantConfig=NS),
        "vllm_cdna2.models.inkling2_mini.dspark_config": NS(
            get_eagle3_aux_layers_from_config=lambda s: s.capture
        ),
    }
    for key, value in modules.items():
        monkeypatch.setitem(sys.modules, key, value)
    spec = spec_from_file_location("vllm_cdna2._test_mini", DATA.parent / "models/inkling2_mini/mini.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "validate_loop_config", lambda config: None)
    monkeypatch.setattr(module, "inspect_pass_caches", lambda *args: [1] * 6 + [3] * 12 + [1] * 6)
    monkeypatch.setattr(module, "constructed_formats", lambda _, formats: formats)
    monkeypatch.setattr(module, "check_version", lambda: "0.35.0+synthetic")
    monkeypatch.setattr("vllm_cdna2.runtime.site_hash", lambda _: "synthetic")
    monkeypatch.setenv("VLLM_CDNA2_EVIDENCE_DIR", str(tmp_path))
    monkeypatch.setenv("VLLM_CDNA2_PROFILE", "default")
    monkeypatch.delenv("VLLM_CDNA2_FUSION", raising=False)
    monkeypatch.delenv("VLLM_CDNA2_DSPARK_FUSION", raising=False)
    target = NS(
        dtype="bfloat16",
        quantization=METHOD,
        hf_config=NS(model_type="inkling2_loop", text_config=NS(num_loop_passes=3)),
    )
    parallel = NS(tensor_parallel_size=1, pipeline_parallel_size=1)
    c = dspark.profile()
    hf = NS(
        **c,
        architectures=[dspark.ARCH],
        is_causal=False,
        sample_from_anchor=False,
        draft_block_size=8,
        dspark_block_size=7,
    )
    draft = NS(
        method="dspark",
        custom_method=None,
        num_speculative_tokens=7,
        capture=tuple(c["target_layer_ids"]),
        target_model_config=target,
        target_parallel_config=parallel,
        draft_tensor_parallel_size=1,
        draft_model_config=NS(hf_config=hf, dtype="bfloat16", quantization=None),
        draft_sample_method="greedy",
        rejection_sample_method="standard",
        enable_adaptive_verification=False,
        prefill_context_kv_only=False,
        quantization=None,
        kv_cache_dtype="bfloat16",
    )
    config = NS(
        speculative_config=draft,
        model_config=target,
        parallel_config=parallel,
        cache_config=NS(cache_dtype="bfloat16", enable_prefix_caching=False),
        quant_config=NS(formats=["nvfp4"] * 20 + ["mxfp8"] * 4),
    )

    def start(arm, request):
        if arm is not None:
            monkeypatch.setenv("VLLM_CDNA2_FUSION", arm)
        if request is not None:
            monkeypatch.setenv("VLLM_CDNA2_DSPARK_FUSION", request)
        module.Inkling2LoopForConditionalGeneration(vllm_config=config)
        return read(tmp_path / "worker-0.json")

    return NS(start=start, config=config, layers=layers, table=table, install=install)


def test_shared_expert_modules_are_independent_of_mini():
    for path in (
        "models/inkling2/backend/moe.py",
        "models/inkling2/backend/ops/cdna2.py",
        "kernels/common/inkling.py",
    ):
        source = (DATA.parent / path).read_text(encoding="utf8")
        assert "inkling2_mini" not in source and "MINI_FUSION" not in source


@pytest.mark.parametrize("arm", ["A", "B"])
@pytest.mark.parametrize("mode", ["ordinary", "dspark", "combined"])
def test_opt_in(mini_worker, arm, mode):
    if mode == "ordinary":
        mini_worker.config.speculative_config = None
    requested = arm if mode == "combined" else None
    worker = mini_worker.start(arm, requested)
    assert worker["method"] == ("none" if mode == "ordinary" else "dspark")
    assert worker["mini_fusion"] == arm
    assert worker.get("dspark_fusion") == requested
    enabled = mode != "dspark"
    assert worker["fusion_enabled"] is enabled
    assert all(layer.mlp._mini_fusion is enabled for layer in mini_worker.layers)
    if enabled:
        mini_worker.install.assert_called_once_with(
            arm, mini_worker.table.return_value if arm == "A" else None
        )
        assert all(
            layer.mlp.expert_fusion is mini_worker.install.return_value for layer in mini_worker.layers
        )
    else:
        mini_worker.install.assert_not_called()
        assert all(layer.mlp.expert_fusion is None for layer in mini_worker.layers)
    if arm == "A" and enabled:
        mini_worker.table.assert_called_once_with("cuda:0")
        assert all(layer.mlp._mini_table is mini_worker.table.return_value for layer in mini_worker.layers)
    else:
        mini_worker.table.assert_not_called()


def test_dspark_control(mini_worker):
    worker = mini_worker.start(None, None)
    assert worker["method"] == "dspark" and worker["mini_fusion"] is None
    assert worker["fusion_enabled"] is False and "dspark_fusion" not in worker
    mini_worker.install.assert_not_called()


@pytest.mark.parametrize("axis", ["pipeline_parallel_size", "tensor_parallel_size"])
def test_ordinary_fusion_requires_single_rank_even_with_local_experts(mini_worker, axis):
    mini_worker.config.speculative_config = None
    setattr(mini_worker.config.parallel_config, axis, 2)
    worker = mini_worker.start("A", None)
    assert worker["fusion_enabled"] is False
    assert all(layer.mlp.expert_fusion is None for layer in mini_worker.layers)
    mini_worker.install.assert_not_called()
    mini_worker.table.assert_not_called()


@pytest.mark.parametrize(
    "arm,request_arm", [(None, "A"), ("A", "B"), ("activation", "activation"), ("A", ""), ("A", "A+B")]
)
def test_reject_wrong_build(mini_worker, arm, request_arm):
    with pytest.raises(ValueError, match="requested Mini fusion"):
        mini_worker.start(arm, request_arm)


@pytest.mark.parametrize(
    "field,value",
    [
        ("speculative_config", None),
        ("speculative_config.method", "dflash2"),
        ("speculative_config.custom_method", "other"),
        ("speculative_config.capture", (0,)),
        ("speculative_config.num_speculative_tokens", 6),
        ("speculative_config.draft_sample_method", "random"),
        ("speculative_config.rejection_sample_method", "synthetic"),
        ("parallel_config.tensor_parallel_size", 2),
        ("parallel_config.pipeline_parallel_size", 2),
        ("cache_config.enable_prefix_caching", True),
        ("experts.ep_size", 2),
    ],
)
def test_reject_incompatible_request(mini_worker, field, value):
    owner = mini_worker.layers[-1].mlp if field.startswith("experts.") else mini_worker.config
    *path, key = field.split(".")
    for name in path:
        owner = getattr(owner, name)
    setattr(owner, key, value)
    with pytest.raises(ValueError, match="Mini fusion|Mini DSpark"):
        mini_worker.start("A", "A")
    mini_worker.table.assert_not_called()
