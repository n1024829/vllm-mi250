"""Exercise Mini target initialisation and receipts without loading ROCm or vLLM."""

import sys
from importlib.util import module_from_spec, spec_from_file_location
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from vllm_cdna2.catalog import DATA, MINI, models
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
            self.visual = getattr(vllm_config, "visual", None)
            self.model = NS(layers=layers)
            self.text_config = vllm_config.model_config.hf_config.text_config

    table = Mock(return_value=object())
    ops = NS(__file__=__file__, fusion=NS(activation_table=table))
    modules = {
        "vllm_cdna2.models.inkling2.backend.loop": NS(Inkling2LoopForConditionalGeneration=Target),
        "vllm_cdna2.models.inkling2.backend.moe": NS(Cdna2MoE=Expert),
        "vllm_cdna2.models.inkling2.backend.ops": NS(cdna2=ops),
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
    monkeypatch.setattr("vllm_cdna2.catalog.checkpoint_check", lambda *args, **kwargs: [])
    monkeypatch.setenv("VLLM_CDNA2_EVIDENCE_DIR", str(tmp_path))
    monkeypatch.delenv("VLLM_CDNA2_DSPARK_FUSION", raising=False)
    text = NS(**models()[MINI]["config"]["text_config"])
    text.loop_share_cache = False
    text.num_loop_passes = 3
    text.loop_core_layers = range(6, 18)
    target = NS(
        dtype="bfloat16",
        model="/model",
        max_model_len=4096,
        logits_processors=None,
        quantization=METHOD,
        hf_config=NS(model_type="inkling2_loop", text_config=text),
    )
    parallel = NS(
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        data_parallel_size=1,
        decode_context_parallel_size=1,
        prefill_context_parallel_size=1,
    )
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
        use_local_argmax_reduction=False,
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
        scheduler_config=NS(max_num_seqs=4, max_num_batched_tokens=512),
        cache_config=NS(cache_dtype="bfloat16", enable_prefix_caching=False, block_size=32),
        load_config=NS(load_format="safetensors", model_loader_extra_config={}),
        quant_config=NS(formats=["nvfp4"] * 20 + ["mxfp8"] * 4),
    )

    def start(arm, request):
        if arm is not None:
            ops.MINI_FUSION = arm
        if request is not None:
            monkeypatch.setenv("VLLM_CDNA2_DSPARK_FUSION", request)
        module.Inkling2LoopForConditionalGeneration(vllm_config=config)
        return read(tmp_path / "worker-0.json")

    return NS(start=start, config=config, layers=layers, table=table)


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
    if arm == "A" and enabled:
        mini_worker.table.assert_called_once_with("cuda:0")
        assert all(layer.mlp._mini_table is mini_worker.table.return_value for layer in mini_worker.layers)
    else:
        mini_worker.table.assert_not_called()


def test_dspark_control(mini_worker):
    worker = mini_worker.start(None, None)
    assert worker["method"] == "dspark" and worker["mini_fusion"] is None
    assert worker["fusion_enabled"] is False and "dspark_fusion" not in worker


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
        ("parallel_config.tensor_parallel_size", 4),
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


def test_mini_vision_dispatch(mini_worker, monkeypatch):
    config = mini_worker.config
    config.speculative_config = None
    config.visual = NS(per_image_linears=False)
    config.compilation_config = NS(cudagraph_mm_encoder=True)
    processing = NS(two_image_profile=lambda model: model.two_images)
    monkeypatch.setitem(sys.modules, "vllm_cdna2.models.inkling2_mini.processing", processing)
    config.model_config.two_images = False
    mini_worker.start(None, None)
    assert not config.visual.per_image_linears
    config.model_config.two_images = True
    with pytest.raises(ValueError, match="eager vision"):
        mini_worker.start(None, None)
    config.compilation_config.cudagraph_mm_encoder = False
    mini_worker.start(None, None)
    assert config.visual.per_image_linears
