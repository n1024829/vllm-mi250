"""Isolated mixed target, BF16 draft, and sampled serving diagnostics."""

import json
import math
import sys
from types import SimpleNamespace as NS

import pytest

from tests.helpers import mini_dspark_bench as bench
from vllm_cdna2 import serve
from vllm_cdna2.catalog import DATA, MINI, models
from vllm_cdna2.io import append, digest, read, rows, save, save_rows, sha
from vllm_cdna2.models.inkling2 import dspark
from vllm_cdna2.models.inkling2_mini import draft_evidence, mini_kv, mini_width, verifier_dispatch
from vllm_cdna2.models.inkling2_mini import dspark_observe as obs
from vllm_cdna2.models.inkling2_mini import mini_kv_dspark as joint
from vllm_cdna2.models.inkling2_mini.draft_evidence import DraftExecution, worker_evidence
from vllm_cdna2.plugin import METHOD
from vllm_cdna2.runtime import runtime


def draft(sampler):
    c = dspark.profile()
    hf = NS(
        **c,
        architectures=[dspark.ARCH],
        is_causal=False,
        sample_from_anchor=False,
        draft_block_size=8,
        dspark_block_size=7,
    )
    return NS(
        method="dspark",
        custom_method=None,
        draft_sample_method=sampler,
        use_local_argmax_reduction=False,
        num_speculative_tokens=7,
        rejection_sample_method="standard",
        enable_adaptive_verification=False,
        prefill_context_kv_only=False,
        kv_cache_dtype="bfloat16",
        quantization=None,
        draft_tensor_parallel_size=1,
        target_parallel_config=NS(tensor_parallel_size=1, pipeline_parallel_size=1),
        target_model_config=NS(
            quantization=METHOD, hf_config=NS(model_type="inkling2_loop", text_config=NS(num_loop_passes=3))
        ),
        draft_model_config=NS(hf_config=hf, dtype="bfloat16", quantization=None),
    )


def enable(monkeypatch, arm, sampler):
    monkeypatch.setattr(joint, "ARM", arm)
    monkeypatch.setenv(joint.ENV, sampler)
    monkeypatch.setenv("VLLM_CDNA2_EVIDENCE_DIR", "/results")
    if arm == "int8":
        monkeypatch.setenv("VLLM_CDNA2_MINI_INT8_KV", "1")


def direct_spec(path, sampler="probabilistic"):
    spec = draft(sampler)
    spec.model = spec.target_model_config.model = spec.draft_model_config.model = str(path)
    spec.target_model_config.logits_processors = None
    spec.draft_model_config.max_model_len = spec.target_model_config.max_model_len = 4096
    spec.target_parallel_config.data_parallel_size = 1
    spec.draft_load_config = spec.attention_backend = None
    # Stock DSpark's default_model copies the target quantiser when model is omitted.
    spec.draft_model_config.quantization = spec.quantization = METHOD
    return spec


@pytest.mark.parametrize("arm", [None, "bf16"])
@pytest.mark.parametrize("slots", [1, 4])
def test_direct_probabilistic(monkeypatch, tmp_path, arm, slots):
    monkeypatch.setattr(joint, "ARM", arm)
    spec = direct_spec(tmp_path)
    capture = (5, 23, 41, 48)
    joint.configure_draft(spec, "TRITON_ATTN")
    joint.validate_draft(spec, capture)
    joint.configure_admission(spec)
    assert spec.target_model_config.quantization == METHOD and spec.attention_backend == "TRITON_ATTN"
    assert spec.draft_model_config.quantization is spec.quantization is None
    assert spec.target_model_config.logits_processors == [joint.POLICY]
    model = spec.target_model_config
    model.dtype = "bfloat16"
    model.hf_config.text_config = NS(
        **models()[MINI]["config"]["text_config"],
        loop_core_layers=range(6, 18),
        loop_share_cache=False,
        num_loop_passes=3,
    )
    config = NS(
        speculative_config=spec,
        model_config=model,
        parallel_config=spec.target_parallel_config,
        scheduler_config=NS(max_num_seqs=slots, max_num_batched_tokens=512),
        cache_config=NS(enable_prefix_caching=False, block_size=32, cache_dtype="bfloat16"),
        load_config=NS(load_format="safetensors", model_loader_extra_config={}),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm_cdna2.models.inkling2_mini.dspark_config",
        NS(get_eagle3_aux_layers_from_config=lambda s: capture),
    )
    monkeypatch.setattr(
        "vllm_cdna2.catalog.checkpoint_check",
        lambda path, hash_weights: [] if (path == str(tmp_path) and hash_weights) else ["missing"],
    )
    joint.validate_target(config)
    for obj, key, bad in (
        (config.cache_config, "enable_prefix_caching", True),
        (config.scheduler_config, "max_num_seqs", 5),
        (config.load_config, "load_format", "dummy"),
        (model, "model", "bad"),
        (model, "logits_processors", []),
    ):
        with monkeypatch.context() as patch, pytest.raises(ValueError):
            patch.setattr(obj, key, bad)
            joint.validate_target(config)
    logits = NS(values=NS(shape=(slots, 7, 200058), dtype="torch.bfloat16"), row_mapping=None)
    worker = NS(
        speculative_config=spec,
        scheduler_config=config.scheduler_config,
        num_query_per_req=8,
        num_speculative_steps=7,
        draft_logits=logits,
        use_local_argmax_reduction=False,
        draft_watermarker=None,
        use_draft_logits=True,
    )
    assert joint.sampler_record(worker)["logits_shape"] == [slots, 7, 200058]
    for obj, key, bad in (
        (worker, "draft_logits", None),
        (worker, "use_draft_logits", False),
        (logits, "row_mapping", object()),
        (logits.values, "shape", (slots, 7, 201024)),
        (logits.values, "dtype", "torch.float32"),
    ):
        with monkeypatch.context() as patch, pytest.raises(ValueError):
            patch.setattr(obj, key, bad)
            joint.sampler_record(worker)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("sampler", ["greedy", "probabilistic"])
def test_direct_image_admission(tmp_path, monkeypatch, sampler):
    spec = direct_spec(tmp_path, sampler)
    target = spec.target_model_config
    image = NS(count=1, width=640, height=640)
    mm = target.multimodal_config = NS(
        get_limit_per_prompt=lambda modality: image.count,
        limit_per_prompt={"image": image},
        enable_mm_embeds=False,
        mm_processor_cache_gb=0,
    )
    with monkeypatch.context() as patch, pytest.raises(ValueError, match="--mm-processor-cache-gb 0"):
        patch.setattr(mm, "mm_processor_cache_gb", 4)
        joint.configure_admission(spec)
    assert target.logits_processors is None
    joint.configure_admission(spec)
    assert target.logits_processors == [joint.GREEDY_IMAGE_POLICY if sampler == "greedy" else joint.POLICY]
    for obj, key, bad in (
        (mm, "enable_mm_embeds", True),
        (target, "model", str(tmp_path / "other")),
        (image, "count", 2),
        (image, "width", 320),
    ):
        with monkeypatch.context() as patch, pytest.raises(ValueError, match="one-image"):
            patch.setattr(obj, key, bad)
            joint.configure_admission(spec)
    with pytest.raises(ValueError, match="one-image"):
        spec.draft_tensor_parallel_size = spec.target_parallel_config.tensor_parallel_size = 2
        joint.configure_admission(spec)


def test_direct_draft_isolation(tmp_path, monkeypatch):
    spec = direct_spec(tmp_path)
    spec.model = spec.draft_model_config.model = str(tmp_path / "mtp")
    joint.configure_draft(spec, "TRITON_ATTN")
    with pytest.raises(ValueError):
        joint.validate_draft(spec, (5, 23, 41, 48))
    spec.quantization = spec.draft_model_config.quantization = None
    joint.validate_draft(spec, (5, 23, 41, 48))
    joint.configure_admission(spec)
    for key, value in (
        ("rejection_sample_method", "synthetic"),
        ("use_local_argmax_reduction", True),
        ("num_speculative_tokens_per_batch_size", [(1, 4, 4)]),
        ("dspark_draft_topk", 3),
    ):
        with monkeypatch.context() as patch, pytest.raises(ValueError):
            patch.setattr(spec, key, value, raising=False)
            joint.validate_draft(spec, (5, 23, 41, 48))
    for key in (joint.ENV, "VLLM_CDNA2_MINI_WIDTH", "VLLM_CDNA2_DSPARK_VARIANT", "VLLM_CDNA2_MINI_INT8_KV"):
        with monkeypatch.context() as patch, pytest.raises(ValueError):
            patch.setenv(key, "1")
            joint.validate_draft(spec, (5, 23, 41, 48))
    spec.target_model_config.logits_processors = ["other"]
    with pytest.raises(ValueError, match="logits processors"):
        joint.configure_admission(spec)
    spec.target_model_config.logits_processors = None
    with monkeypatch.context() as patch, pytest.raises(ValueError, match="logits processors"):
        patch.setattr("importlib.metadata.entry_points", lambda group: ["external"])
        joint.configure_admission(spec)
    with monkeypatch.context() as patch, pytest.raises(ValueError, match="Python frontend"):
        patch.setenv("VLLM_USE_RUST_FRONTEND", "1")
        joint.configure_admission(spec)
    spec.attention_backend = "FLASH_ATTN"
    with pytest.raises(ValueError, match="TRITON_ATTN"):
        joint.configure_draft(spec, "TRITON_ATTN")
    monkeypatch.setattr(joint, "ARM", "int8")
    with pytest.raises(ValueError, match="isolated"):
        joint.validate_draft(spec, (5, 23, 41, 48))


def test_direct_worker_first_request(monkeypatch, tmp_path):
    import importlib.util
    import logging

    spec = direct_spec(tmp_path)
    joint.configure_draft(spec, "TRITON_ATTN")
    target = NS(model=NS(layers=object()), allow_patterns_overrides=[dspark.TARGET_WEIGHT])
    model = NS(get_language_model=lambda: target)
    mtp = NS(allow_patterns_overrides=[dspark.WEIGHT])
    events = []

    class Stock:
        def load_model(self, target_model):
            self.model = self.load_draft_model(target_model, set())
            self.draft_logits = NS(values=NS(dtype="torch.bfloat16", shape=(4, 7, 200058)))

        def load_draft_model(self, target_model, names):
            return mtp

        def propose(self, **kwargs):
            events.append("propose")
            return 123

    monkeypatch.delenv("VLLM_CDNA2_EVIDENCE_DIR", raising=False)
    monkeypatch.setitem(sys.modules, "vllm.logger", NS(init_logger=logging.getLogger))
    monkeypatch.setitem(sys.modules, "vllm.models.inkling2.speculator", NS(Inkling2DSparkSpeculator=Stock))
    module = importlib.util.spec_from_file_location(
        "vllm_cdna2.test_worker", DATA.parent / "models/inkling2_mini/dspark_worker.py"
    )
    implementation = importlib.util.module_from_spec(module)
    module.loader.exec_module(implementation)
    monkeypatch.setattr(implementation, "runtime_draft", lambda path: events.append(path))
    monkeypatch.setattr(implementation, "bindings", lambda *args: {})
    monkeypatch.setattr(joint, "check_caches", lambda *args: events.append(args))
    worker = implementation.MiniDSparkSpeculator()
    worker.speculative_config = spec
    worker.draft_model_config = spec.draft_model_config
    worker.scheduler_config = NS(max_num_seqs=4)
    worker.num_query_per_req, worker.num_speculative_steps = 8, 7
    worker.use_local_argmax_reduction, worker.use_draft_logits = False, True
    worker.draft_watermarker = None
    worker.load_model(model)
    worker.propose(dummy_run=True)
    worker.propose(is_profile=True)
    assert worker.propose() == worker.propose() == 123
    assert events == [
        str(tmp_path),
        "propose",
        "propose",
        (target.model.layers, mtp, "bf16", 1),
        "propose",
        "propose",
    ]
    assert not hasattr(worker, "_joint_layers") and not list(tmp_path.iterdir())
    mtp.secondary_weights = ["unexpected"]
    with pytest.raises(ValueError, match="mtp.safetensors"):
        worker.load_model(model)


def target_config(
    spec,
    *,
    length=4096,
    slots=4,
    batch=512,
    prefix=False,
    cache_dtype="bfloat16",
    cache_extra=None,
):
    model = spec.target_model_config
    model.dtype = "bfloat16"
    model.max_model_len = length
    model.hf_config.text_config = NS(
        **models()[MINI]["config"]["text_config"],
        loop_core_layers=range(6, 18),
        loop_share_cache=False,
        num_loop_passes=3,
    )
    scheduler = NS(max_num_seqs=slots, max_num_batched_tokens=batch, scheduler_cls=None)
    cache = NS(enable_prefix_caching=prefix, block_size=32, cache_dtype=cache_dtype)
    for key, value in (cache_extra or {}).items():
        setattr(cache, key, value)
    return NS(
        speculative_config=spec,
        model_config=model,
        parallel_config=spec.target_parallel_config,
        scheduler_config=scheduler,
        cache_config=cache,
        load_config=NS(load_format="safetensors", model_loader_extra_config={}),
    )


def patch_target(monkeypatch, capture=(5, 23, 41, 48)):
    monkeypatch.setitem(
        sys.modules,
        "vllm_cdna2.models.inkling2_mini.dspark_config",
        NS(get_eagle3_aux_layers_from_config=lambda spec: capture),
    )
    monkeypatch.setattr("vllm_cdna2.catalog.checkpoint_check", lambda path, hash_weights: [])
    monkeypatch.setattr("importlib.metadata.entry_points", lambda group: [])


def direct_tp(tmp_path, monkeypatch, tp, *, sampler="probabilistic", arm=None):
    monkeypatch.setattr(joint, "ARM", arm)
    spec = direct_spec(tmp_path, sampler)
    spec.target_parallel_config.tensor_parallel_size = tp
    spec.draft_tensor_parallel_size = tp
    joint.configure_draft(spec, "TRITON_ATTN")
    return spec


@pytest.mark.parametrize("tp", [1, 2])
@pytest.mark.parametrize("kv", ["auto", "bfloat16"])
def test_tp_admission(monkeypatch, tmp_path, tp, kv):
    spec = direct_tp(tmp_path, monkeypatch, tp)
    spec.kv_cache_dtype = kv
    capture = (5, 23, 41, 48)
    joint.validate_draft(spec, capture)
    joint.configure_admission(spec)
    assert joint.settings(spec) == "probabilistic"
    patch_target(monkeypatch)
    joint.validate_target(target_config(spec))
    assert spec.target_model_config.logits_processors == [joint.POLICY]


@pytest.mark.parametrize("tp", [1, 2])
def test_direct_greedy_tp_admission(monkeypatch, tmp_path, tp):
    spec = direct_tp(tmp_path, monkeypatch, tp, sampler="greedy")
    capture = (5, 23, 41, 48)
    assert joint.direct(spec)
    joint.validate_draft(spec, capture)
    joint.configure_admission(spec)
    assert joint.settings(spec) == "greedy"
    patch_target(monkeypatch)
    joint.validate_target(target_config(spec))
    assert spec.target_model_config.logits_processors is None
    with monkeypatch.context() as patch, pytest.raises(ValueError):
        patch.setattr(spec, "draft_sample_method", "invalid")
        assert not joint.direct(spec)
        joint.validate_draft(spec, capture)


@pytest.mark.parametrize(
    "change",
    [
        ("tp", 3),
        ("tp", 4),
        ("tp", 8),
        ("tp", 16),
        ("pp", 2),
        ("decode_cp", 2),
        ("prefill_cp", 2),
        ("dp", 2),
        ("draft_tp", 1),
    ],
)
def test_tp_rejected(monkeypatch, tmp_path, change):
    spec = direct_tp(tmp_path, monkeypatch, 2)
    parallel = spec.target_parallel_config
    key, bad = change
    if key == "tp":
        parallel.tensor_parallel_size = spec.draft_tensor_parallel_size = bad
    elif key == "pp":
        parallel.pipeline_parallel_size = bad
    elif key == "decode_cp":
        parallel.decode_context_parallel_size = bad
    elif key == "prefill_cp":
        parallel.prefill_context_parallel_size = bad
    elif key == "dp":
        parallel.data_parallel_size = bad
    else:
        spec.draft_tensor_parallel_size = bad
    with pytest.raises(ValueError):
        joint.validate_draft(spec, (5, 23, 41, 48))
    with pytest.raises(ValueError):
        joint.configure_admission(spec)


def test_tp_target_parallel_rejected(monkeypatch, tmp_path):
    spec = direct_tp(tmp_path, monkeypatch, 2)
    capture = (5, 23, 41, 48)
    joint.validate_draft(spec, capture)
    joint.configure_admission(spec)
    patch_target(monkeypatch)
    config = target_config(spec)
    joint.validate_target(config)
    for parallel in (
        NS(tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1),
        NS(tensor_parallel_size=4, pipeline_parallel_size=1, data_parallel_size=1),
        NS(tensor_parallel_size=2, pipeline_parallel_size=2, data_parallel_size=1),
        NS(
            tensor_parallel_size=2,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            decode_context_parallel_size=2,
        ),
        NS(
            tensor_parallel_size=2,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            prefill_context_parallel_size=2,
        ),
        NS(tensor_parallel_size=2, pipeline_parallel_size=1, data_parallel_size=2),
    ):
        with monkeypatch.context() as patch, pytest.raises(ValueError):
            patch.setattr(config, "parallel_config", parallel)
            joint.validate_target(config)


def test_tp2_packed_256k_requires_explicit_profile(monkeypatch, tmp_path):
    capture = (5, 23, 41, 48)
    spec = direct_tp(tmp_path, monkeypatch, 2, sampler="greedy")
    spec.target_model_config.max_model_len = spec.draft_model_config.max_model_len = joint.SHARED_WINDOW
    with pytest.raises(ValueError):
        joint.validate_draft(spec, capture)
    with pytest.raises(ValueError):
        joint.configure_admission(spec)
    monkeypatch.setenv("VLLM_CDNA2_MINI_PROFILE", "256k-shared")
    joint.validate_draft(spec, capture)
    joint.configure_admission(spec)
    tp1 = direct_tp(tmp_path, monkeypatch, 1, sampler="greedy")
    monkeypatch.delenv("VLLM_CDNA2_MINI_PROFILE", raising=False)
    tp1.target_model_config.max_model_len = tp1.draft_model_config.max_model_len = joint.SHARED_WINDOW
    joint.validate_draft(tp1, capture)
    joint.configure_admission(tp1)


@pytest.mark.parametrize("arm", ["bf16", "int8"])
def test_packed_diagnostic_tp1(monkeypatch, tmp_path, arm):
    spec = direct_tp(tmp_path, monkeypatch, 2, arm=None)
    capture = (5, 23, 41, 48)
    monkeypatch.setattr(joint, "ARM", arm)
    monkeypatch.delenv(joint.ENV, raising=False)
    monkeypatch.delenv("VLLM_CDNA2_EVIDENCE_DIR", raising=False)
    monkeypatch.delenv("VLLM_CDNA2_MINI_INT8_KV", raising=False)
    with pytest.raises(ValueError):
        joint.settings(spec)
    with pytest.raises(ValueError):
        joint.validate_draft(spec, capture)
    monkeypatch.setenv(joint.ENV, "greedy")
    monkeypatch.setenv("VLLM_CDNA2_EVIDENCE_DIR", str(tmp_path))
    if arm == "int8":
        monkeypatch.setenv("VLLM_CDNA2_MINI_INT8_KV", "1")
    with pytest.raises(ValueError):
        joint.validate_draft(spec, capture)
    with pytest.raises(ValueError):
        joint.settings(spec)


def test_width_diagnostic_tp1(monkeypatch, tmp_path):
    spec = direct_tp(tmp_path, monkeypatch, 2)
    with pytest.raises(ValueError, match="TP1"):
        mini_width.configure(spec, "seven", (5, 23, 41, 48))


def test_tp_rejects_int8_and_mixed_kv(monkeypatch, tmp_path):
    capture = (5, 23, 41, 48)
    for kv in ("int8", "fp8"):
        spec = direct_tp(tmp_path, monkeypatch, 2)
        spec.kv_cache_dtype = kv
        with pytest.raises(ValueError):
            joint.validate_draft(spec, capture)
    spec = direct_tp(tmp_path, monkeypatch, 2)
    joint.validate_draft(spec, capture)
    joint.configure_admission(spec)
    patch_target(monkeypatch)
    with pytest.raises(ValueError):
        joint.validate_target(target_config(spec, cache_dtype="int8"))
    with pytest.raises(ValueError):
        joint.validate_target(target_config(spec, cache_extra={"kv_cache_dtype_skip_layers": ["layer"]}))
    with monkeypatch.context() as patch:
        patch.setenv("VLLM_CDNA2_MINI_INT8_KV", "1")
        with pytest.raises(ValueError):
            joint.settings(spec)
        with pytest.raises(ValueError):
            joint.validate_draft(spec, capture)


def test_mini_kv_ordinary_tp1_guard():
    def config(tp):
        text = NS(**models()[MINI]["config"]["text_config"])
        text.loop_share_cache = False
        text.num_loop_passes = 3
        text.loop_core_layers = range(6, 18)
        return NS(
            speculative_config=None,
            parallel_config=NS(
                tensor_parallel_size=tp,
                pipeline_parallel_size=1,
                data_parallel_size=1,
                decode_context_parallel_size=1,
                prefill_context_parallel_size=1,
            ),
            cache_config=NS(cache_dtype="bfloat16", block_size=32),
            model_config=NS(dtype="bfloat16", hf_config=NS(model_type="inkling2_loop", text_config=text)),
            scheduler_config=NS(disable_hybrid_kv_cache_manager=False),
        )

    mini_kv.validate(config(1), "1")
    for tp in (2, 4):
        with pytest.raises(ValueError, match="ordinary Mini TP1"):
            mini_kv.validate(config(tp), "1")
    for tp in (1, 2):
        mini_kv.validate(config(tp), "1", dspark=True)
    for tp in (0, 3, 4, 8, 16):
        with pytest.raises(ValueError):
            mini_kv.validate(config(tp), "1", dspark=True)
    for key, value in (
        ("cache_dtype", "int8"),
        ("kv_cache_dtype_skip_layers", ["layer"]),
    ):
        cfg = config(2)
        setattr(cfg.cache_config, key, value)
        with pytest.raises(ValueError):
            mini_kv.validate(cfg, "1", dspark=True)
    for field in (
        "pipeline_parallel_size",
        "data_parallel_size",
        "decode_context_parallel_size",
        "prefill_context_parallel_size",
    ):
        cfg = config(2)
        setattr(cfg.parallel_config, field, 2)
        with pytest.raises(ValueError):
            mini_kv.validate(cfg, "1", dspark=True)


def test_layout_tp():
    expected = {
        1: (("bfloat16", (8, 32, 256)), ("bfloat16", (8, 8, 1024))),
        2: (("bfloat16", (4, 32, 256)), ("bfloat16", (4, 4, 2048))),
    }
    for tp, (attn, conv) in expected.items():
        got = joint.layout("bf16", tp)
        assert got == dict(full=attn, local=attn, draft=attn, conv=conv)
        page = 131072 if tp == 1 else 65536
        for dtype, shape in got.values():
            assert math.prod(shape) * 2 == page
    int8 = dict(
        full=("int8", (8, 64, 264)),
        local=("bfloat16", (8, 32, 256)),
        draft=("bfloat16", (8, 32, 256)),
        conv=("bfloat16", (8, 8, 1024)),
    )
    assert joint.layout("int8") == joint.layout("int8", 1) == int8
    for tp in (0, 3, 4, 8, 16):
        with pytest.raises(ValueError):
            joint.layout("bf16", tp)
    with pytest.raises(ValueError, match="TP1 only"):
        joint.layout("int8", 2)
    with pytest.raises(ValueError, match="Unknown"):
        joint.layout("fp8")


class FakeCache:
    def __init__(self, dtype, shape):
        self.dtype = f"torch.{dtype}"
        self.shape = shape
        self.ndim = len(shape)

    def stride(self, dim):
        return 1


def cache_layers(arm, tp):
    def owner(kind):
        dtype, shape = joint.layout(arm, tp)[kind]
        return NS(kv_cache=FakeCache(dtype, (1, *shape)))

    layers = []
    for i in range(24):
        kind = "full" if i in (5, 11, 17, 23) else "local"
        n = 3 if 6 <= i < 18 else 1
        attn = owner(kind)
        attn.pass_caches = [owner(kind) for _ in range(n - 1)]
        attn.is_local = kind == "local"
        layers.append(NS(attn=attn, conv_states=[owner("conv") for _ in range(n)]))
    drafts = [NS(self_attn=NS(attn=owner("draft"))) for _ in range(3)]
    return layers, NS(model=NS(layers=drafts))


@pytest.mark.parametrize("arm,tp", [("bf16", 1), ("bf16", 2), ("int8", 1)])
def test_check_caches_tp(arm, tp):
    layers, draft = cache_layers(arm, tp)
    assert sum(joint.check_caches(layers, draft, arm, tp).values()) == 99
    bad_shape = (8, 32, 256) if tp != 1 else (4, 32, 256)
    draft.model.layers[1].self_attn.attn.kv_cache = FakeCache("bfloat16", (1, *bad_shape))
    with pytest.raises(ValueError, match="draft"):
        joint.check_caches(layers, draft, arm, tp)
    with pytest.raises(ValueError):
        joint.check_caches(layers, draft, "int8" if arm == "bf16" else "bf16", tp)


def test_record_caches_tp(monkeypatch, tmp_path):
    monkeypatch.setenv("VLLM_CDNA2_EVIDENCE_DIR", str(tmp_path))
    sampler = dict(target="bf16", sampler="probabilistic", rejection="standard", logits_shape=[4, 7, 200058])
    for tp in (1, 2):
        layers, draft = cache_layers("bf16", tp)
        worker = NS(
            model=draft,
            _verifier_launches=NS(flush=lambda: None),
            _joint_sampler=dict(sampler),
        )
        monkeypatch.setattr(joint, "ARM", None)
        joint.record_caches(worker, layers, tp)
        receipt = read(tmp_path / "joint.json")
        assert receipt["layout"] == json.loads(json.dumps(joint.layout("bf16", tp)))
        assert receipt["bound"] == dict(full=8, local=40, conv=48, draft=3)
    layers, draft = cache_layers("bf16", 2)
    worker = NS(
        model=draft,
        _verifier_launches=NS(flush=lambda: None),
        _joint_sampler=dict(sampler),
    )
    monkeypatch.setattr(joint, "ARM", "bf16")
    with pytest.raises(ValueError, match="TP1"):
        joint.record_caches(worker, layers, 2)


def draft_batch():
    return NS(
        req_ids=["r0"],
        num_reqs=1,
        idx_mapping_np=[0],
        num_scheduled_tokens=[8],
        num_tokens=8,
        num_tokens_after_padding=8,
        num_computed_tokens_np=[0],
        prefill_len_np=[64],
        num_draft_tokens=7,
        num_draft_tokens_per_req=[7],
        is_prefilling_np=[False],
        has_prefill=False,
        decode_graph_eligible=True,
    )


class StockDraft:
    num_query_per_req = 8

    def _precompute_context_kv(self, start, end, dummy_run=False):
        return None

    def _generate_draft(self):
        pass

    def _prepare_graph_replay(self):
        pass

    def propose(self, batch, *args, **kwargs):
        self._prepare_graph_replay()
        return "ok"


class DraftWorker(DraftExecution, StockDraft):
    pass


@pytest.mark.parametrize("tp", [1, 2])
def test_worker_evidence_paths_tp(monkeypatch, tmp_path, tp):
    root = tmp_path / "evidence"
    root.mkdir()
    start = "start-id"
    obs.arm(root, start)
    save(root / "draft-phase.json", dict(start_id=start, phase="measured-0"))
    monkeypatch.setenv("VLLM_CDNA2_EVIDENCE_DIR", str(root))
    spec = direct_spec(tmp_path)
    spec.target_parallel_config.tensor_parallel_size = spec.draft_tensor_parallel_size = tp
    if tp == 1:
        monkeypatch.setitem(sys.modules, "vllm.distributed", None)
    else:
        ranks = {"rank": 0}
        monkeypatch.setitem(
            sys.modules,
            "vllm.distributed",
            NS(get_tensor_model_parallel_rank=lambda: ranks["rank"]),
        )
    for rank in range(tp):
        if tp > 1:
            ranks["rank"] = rank
        worker = DraftWorker()
        worker.speculative_config = spec
        obs.observe_worker(worker, root)
        assert worker.propose(draft_batch(), num_speculative_tokens=7) == "ok"
    names = ["draft-observe.json", "draft-phase.json"]
    files = ["draft-calls.jsonl", "draft-worker.jsonl", "draft-execution.json"]
    if tp == 1:
        assert sorted(path.name for path in root.iterdir()) == sorted([*names, *files])
        assert not list(root.glob("rank-*"))
        directories = [root]
    else:
        assert sorted(path.name for path in root.iterdir()) == sorted(
            [*names, *(f"rank-{rank}" for rank in range(tp))]
        )
        directories = [root / f"rank-{rank}" for rank in range(tp)]
    for directory in directories:
        if directory != root:
            assert sorted(path.name for path in directory.iterdir()) == sorted(files)
        calls = rows(directory / "draft-calls.jsonl")
        workers = rows(directory / "draft-worker.jsonl")
        assert len(calls) == len(workers) == 1
        assert calls[0]["seq"] == workers[0]["seq"] == 0
        assert calls[0]["start_id"] == start and workers[0]["start_sha256"] == digest(start)
        assert calls[0]["phase"] == workers[0]["phase"] == "measured-0"
        assert read(directory / "draft-execution.json") == dict(
            speculator="DraftWorker", modes=["decode-graph"], width=8
        )


@pytest.mark.parametrize("sampler", ["greedy", "probabilistic"])
@pytest.mark.parametrize("tp", [1, 2])
def test_direct_worker_evidence_receipt(monkeypatch, tmp_path, sampler, tp):
    import importlib.util
    import logging

    root = tmp_path / "evidence"
    spec = direct_spec(tmp_path, sampler)
    spec.target_parallel_config.tensor_parallel_size = spec.draft_tensor_parallel_size = tp
    joint.configure_draft(spec, "TRITON_ATTN")
    monkeypatch.setattr(joint, "ARM", None)
    for key in (
        joint.ENV,
        "VLLM_CDNA2_MINI_PROFILE",
        "VLLM_CDNA2_MINI_WIDTH",
        "VLLM_CDNA2_MINI_INT8_KV",
        "VLLM_CDNA2_DSPARK_VARIANT",
        "VLLM_CDNA2_DSPARK_FUSION",
        "VLLM_CDNA2_MINI_SNAPSHOT",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("VLLM_CDNA2_EVIDENCE_DIR", str(root))
    if tp == 1:
        monkeypatch.setitem(sys.modules, "vllm.distributed", None)
    else:
        ranks = {"rank": 0}
        monkeypatch.setitem(
            sys.modules, "vllm.distributed", NS(get_tensor_model_parallel_rank=lambda: ranks["rank"])
        )
    want = sampler == "probabilistic"
    counts = dict(full=8, local=40, conv=48, draft=3)
    events = []

    class Stock:
        def load_model(self, target_model):
            self.model = self.load_draft_model(target_model, set())
            if want:
                self.draft_logits = NS(values=NS(dtype="torch.bfloat16", shape=(4, 7, 200058)))

        def load_draft_model(self, target_model, names):
            self.mtp = NS(allow_patterns_overrides=[dspark.WEIGHT])
            return self.mtp

        def propose(self, **kwargs):
            events.append("propose")
            return 123

    monkeypatch.setitem(sys.modules, "vllm.logger", NS(init_logger=logging.getLogger))
    monkeypatch.setitem(sys.modules, "vllm.models.inkling2.speculator", NS(Inkling2DSparkSpeculator=Stock))
    module = importlib.util.spec_from_file_location(
        "vllm_cdna2.test_worker_evidence", DATA.parent / "models/inkling2_mini/dspark_worker.py"
    )
    implementation = importlib.util.module_from_spec(module)
    module.loader.exec_module(implementation)
    monkeypatch.setattr(implementation, "runtime_draft", lambda path: None)
    monkeypatch.setattr(implementation, "bindings", lambda *args: {})
    monkeypatch.setattr(joint, "check_caches", lambda *args: (events.append(args), counts)[1])
    for rank in range(tp):
        events.clear()
        if tp > 1:
            ranks["rank"] = rank
        target = NS(model=NS(layers=object()), allow_patterns_overrides=[dspark.TARGET_WEIGHT])
        model = NS(get_language_model=lambda: target)
        worker = implementation.MiniDSparkSpeculator()
        worker.speculative_config = spec
        worker.draft_model_config = spec.draft_model_config
        worker.scheduler_config = NS(max_num_seqs=4)
        worker.num_query_per_req, worker.num_speculative_steps = 8, 7
        worker.use_local_argmax_reduction, worker.use_draft_logits = False, want
        worker.draft_watermarker = None
        worker.load_model(model)
        worker.propose(dummy_run=True)
        worker.propose(is_profile=True)
        assert worker.propose() == worker.propose() == 123
        assert events[:2] == ["propose", "propose"]
        assert events[2] == (target.model.layers, worker.mtp, "bf16", tp)
        assert events[3:] == ["propose", "propose"]
        output = root if tp == 1 else root / f"rank-{rank}"
        assert read(output / "draft.json") == {}
        expected = dict(
            target="bf16",
            sampler=sampler,
            rejection="standard",
            logits_shape=[4, 7, 200058] if want else None,
            bound=counts,
            layout=json.loads(json.dumps(joint.layout("bf16", tp))),
        )
        if tp > 1:
            expected.update(rank=rank, tp=tp, status="verified")
        assert read(output / "joint.json") == expected
    if tp == 1:
        assert not list(root.glob("rank-*"))
    else:
        assert set(path.name for path in root.iterdir()) == {f"rank-{rank}" for rank in range(tp)}
        assert not any(
            (root / name).exists()
            for name in ("draft.json", "joint.json", "draft-worker.jsonl", "draft-calls.jsonl")
        )


def test_direct_worker_optional_artifacts_use_rank_dirs(monkeypatch, tmp_path):
    import importlib.util
    import logging

    root = tmp_path / "evidence"
    spec = direct_spec(tmp_path, "greedy")
    spec.target_parallel_config.tensor_parallel_size = spec.draft_tensor_parallel_size = 2
    joint.configure_draft(spec, "TRITON_ATTN")
    monkeypatch.setattr(joint, "ARM", None)
    for key in (
        joint.ENV,
        "VLLM_CDNA2_MINI_PROFILE",
        "VLLM_CDNA2_MINI_WIDTH",
        "VLLM_CDNA2_MINI_INT8_KV",
        "VLLM_CDNA2_DSPARK_FUSION",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("VLLM_CDNA2_EVIDENCE_DIR", str(root))
    monkeypatch.setenv("VLLM_CDNA2_MINI_SNAPSHOT", "1")
    monkeypatch.setenv("VLLM_CDNA2_DSPARK_VARIANT", "sparse")
    monkeypatch.setitem(sys.modules, "vllm.distributed", NS(get_tensor_model_parallel_rank=lambda: 1))

    class Stock:
        def load_model(self, target_model):
            self.model = self.load_draft_model(target_model, set())

        def load_draft_model(self, target_model, names):
            self.mtp = NS(allow_patterns_overrides=[dspark.WEIGHT])
            return self.mtp

    monkeypatch.setitem(sys.modules, "vllm.logger", NS(init_logger=logging.getLogger))
    monkeypatch.setitem(sys.modules, "vllm.models.inkling2.speculator", NS(Inkling2DSparkSpeculator=Stock))
    module = importlib.util.spec_from_file_location(
        "vllm_cdna2.test_worker_artifacts", DATA.parent / "models/inkling2_mini/dspark_worker.py"
    )
    implementation = importlib.util.module_from_spec(module)
    module.loader.exec_module(implementation)
    monkeypatch.setattr(implementation, "runtime_draft", lambda path: None)
    monkeypatch.setattr(implementation, "bindings", lambda *args: {})
    monkeypatch.setattr(implementation, "snapshot_loaders", lambda *args: {"loaders": []})
    monkeypatch.setattr(
        joint, "sampler_record", lambda worker: dict(target="bf16", sampler="greedy", logits_shape=None)
    )
    target = NS(model=NS(layers=object()), allow_patterns_overrides=[dspark.TARGET_WEIGHT])
    worker = implementation.MiniDSparkSpeculator()
    worker.speculative_config = spec
    worker.draft_model_config = spec.draft_model_config
    worker.scheduler_config = NS(max_num_seqs=4)
    worker.num_query_per_req, worker.num_speculative_steps = 8, 7
    worker.use_local_argmax_reduction, worker.use_draft_logits = False, False
    worker.draft_watermarker = None
    worker.load_model(NS(get_language_model=lambda: target))
    output = root / "rank-1"
    assert read(output / "draft.json") == {}
    assert read(output / "snapshot.json") == {"loaders": {"loaders": []}, "lock": None}
    assert read(output / "draft-checkpoint.json") is None
    assert set(path.name for path in root.iterdir()) == {"rank-1"}
    assert set(path.name for path in output.iterdir()) == {
        "draft.json",
        "snapshot.json",
        "draft-checkpoint.json",
    }


@pytest.mark.parametrize(
    "stub",
    [
        None,
        NS(get_tensor_model_parallel_rank=lambda: None),
        NS(get_tensor_model_parallel_rank=lambda: -1),
        NS(get_tensor_model_parallel_rank=lambda: 2),
        NS(get_tensor_model_parallel_rank=lambda: "0"),
        NS(get_tensor_model_parallel_rank=lambda: True),
        NS(get_tensor_model_parallel_rank=lambda: (_ for _ in ()).throw(RuntimeError("no rank"))),
    ],
)
def test_worker_evidence_rank_fails_closed(monkeypatch, tmp_path, stub):
    spec = direct_spec(tmp_path)
    spec.target_parallel_config.tensor_parallel_size = spec.draft_tensor_parallel_size = 2
    monkeypatch.setitem(sys.modules, "vllm.distributed", stub)
    with pytest.raises(ValueError, match="tensor-parallel rank"):
        worker_evidence(NS(speculative_config=spec), tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("tp", [0, 3, 4, 8, 16, True, "2", None])
def test_worker_evidence_invalid_tp_fails_closed(tmp_path, tp):
    spec = direct_spec(tmp_path)
    spec.target_parallel_config.tensor_parallel_size = spec.draft_tensor_parallel_size = tp
    with pytest.raises(ValueError, match="TP1 or TP2"):
        worker_evidence(NS(speculative_config=spec), tmp_path)


def test_direct_worker_rank_fails_closed(monkeypatch, tmp_path):
    import importlib.util
    import logging

    spec = direct_spec(tmp_path, "greedy")
    spec.target_parallel_config.tensor_parallel_size = spec.draft_tensor_parallel_size = 2
    joint.configure_draft(spec, "TRITON_ATTN")
    monkeypatch.setattr(joint, "ARM", None)
    for key in (
        joint.ENV,
        "VLLM_CDNA2_MINI_PROFILE",
        "VLLM_CDNA2_MINI_WIDTH",
        "VLLM_CDNA2_MINI_INT8_KV",
        "VLLM_CDNA2_DSPARK_VARIANT",
        "VLLM_CDNA2_DSPARK_FUSION",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("VLLM_CDNA2_EVIDENCE_DIR", str(tmp_path / "evidence"))

    class Stock:
        def load_model(self, target_model):
            self.model = self.load_draft_model(target_model, set())

        def load_draft_model(self, target_model, names):
            return NS(allow_patterns_overrides=[dspark.WEIGHT])

    monkeypatch.setitem(sys.modules, "vllm.logger", NS(init_logger=logging.getLogger))
    monkeypatch.setitem(sys.modules, "vllm.models.inkling2.speculator", NS(Inkling2DSparkSpeculator=Stock))
    monkeypatch.setitem(sys.modules, "vllm.distributed", None)
    module = importlib.util.spec_from_file_location(
        "vllm_cdna2.test_worker_rank", DATA.parent / "models/inkling2_mini/dspark_worker.py"
    )
    implementation = importlib.util.module_from_spec(module)
    module.loader.exec_module(implementation)
    monkeypatch.setattr(implementation, "runtime_draft", lambda path: None)
    monkeypatch.setattr(implementation, "bindings", lambda *args: {})
    worker = implementation.MiniDSparkSpeculator()
    worker.speculative_config = spec
    worker.draft_model_config = spec.draft_model_config
    worker.scheduler_config = NS(max_num_seqs=4)
    target = NS(model=NS(layers=object()), allow_patterns_overrides=[dspark.TARGET_WEIGHT])
    with pytest.raises(ValueError, match="tensor-parallel rank"):
        worker.load_model(NS(get_language_model=lambda: target))
    assert not (tmp_path / "evidence").exists()


def test_worker_directories_tp1_tp2(tmp_path):
    root = tmp_path / "evidence"
    root.mkdir()
    assert draft_evidence.worker_directories(root) == [root]
    assert draft_evidence.worker_directories(root, 1) == [root]
    for rank in range(2):
        (root / f"rank-{rank}").mkdir()
    assert draft_evidence.worker_directories(root) == [root / "rank-0", root / "rank-1"]
    assert draft_evidence.worker_directories(root, 2) == [root / "rank-0", root / "rank-1"]
    with pytest.raises(ValueError, match="Unexpected per-rank evidence for TP1"):
        draft_evidence.worker_directories(root, 1)
    with pytest.raises(ValueError, match="TP1 or TP2"):
        draft_evidence.worker_directories(root, 3)


@pytest.mark.parametrize("name", draft_evidence.ROOT_WORKER_FILES)
def test_worker_directories_rejects_mixed_root_files(tmp_path, name):
    root = tmp_path / "evidence"
    root.mkdir()
    for rank in range(2):
        (root / f"rank-{rank}").mkdir()
    (root / name).write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="Mixed TP1 and per-rank"):
        draft_evidence.worker_directories(root)
    with pytest.raises(ValueError, match="Mixed TP1 and per-rank"):
        draft_evidence.worker_directories(root, 2)


def test_worker_directories_rejects_incomplete_malformed_and_tp4(tmp_path):
    incomplete = tmp_path / "incomplete"
    incomplete.mkdir()
    (incomplete / "rank-0").mkdir()
    with pytest.raises(ValueError, match="Incomplete per-rank"):
        draft_evidence.worker_directories(incomplete, 2)
    with pytest.raises(ValueError, match="Unexpected per-rank evidence for TP1"):
        draft_evidence.worker_directories(incomplete)
    (incomplete / "rank-2").mkdir()
    with pytest.raises(ValueError, match="Incomplete per-rank"):
        draft_evidence.worker_directories(incomplete)
    malformed = tmp_path / "malformed"
    malformed.mkdir()
    (malformed / "rank-00").mkdir()
    (malformed / "rank-1").mkdir()
    with pytest.raises(ValueError, match="Malformed per-rank"):
        draft_evidence.worker_directories(malformed)
    tp4 = tmp_path / "tp4"
    tp4.mkdir()
    for rank in range(4):
        (tp4 / f"rank-{rank}").mkdir()
    with pytest.raises(ValueError, match="TP1 or TP2"):
        draft_evidence.worker_directories(tp4)
    with pytest.raises(ValueError, match="TP1 or TP2"):
        draft_evidence.worker_directories(tp4, 4)


def write_draft_evidence(directory, start, *, measured_extra=0):
    directory.mkdir(parents=True, exist_ok=True)
    calls = []
    for phase, count in (("recovery", 1), ("measured-0", 1 + measured_extra)):
        for _ in range(count):
            calls.append(
                dict(
                    start_id=start,
                    phase=phase,
                    seq=len(calls),
                    speculator="MiniDSparkSpeculator",
                    query_width=8,
                    num_reqs=1,
                    width=8,
                    padded=8,
                    draft_tokens=7,
                    scheduled=[8],
                    is_prefilling=[False],
                    has_prefill=False,
                    decode_graph_eligible=True,
                    execution="decode-graph",
                )
            )
    save_rows(directory / "draft-calls.jsonl", calls)
    save(
        directory / "draft-execution.json",
        dict(speculator="MiniDSparkSpeculator", modes=["decode-graph"], width=8),
    )


def test_verify_calls_tp1_root_compatible(tmp_path):
    root = tmp_path / "evidence"
    start = "start"
    write_draft_evidence(root, start)
    save(root / "draft-phase.json", dict(start_id=start, phase="measured-0"))
    assert draft_evidence.verify_calls(root, start, "decode-graph", 1, 0, 1, 8) == dict(
        start_id=start,
        mode="decode-graph",
        by_phase={"recovery": {"serial/decode-graph": 1}, "measured-0": {"serial/decode-graph": 1}},
        steps=1,
        measured_serial=1,
        calls_sha256=sha(root / "draft-calls.jsonl"),
        lifetime_modes=["decode-graph"],
    )


def test_verify_calls_tp2_per_rank_and_fail_closed(tmp_path):
    root = tmp_path / "evidence"
    start = "start"
    root.mkdir()
    save(root / "draft-phase.json", dict(start_id=start, phase="measured-0"))
    for rank in range(2):
        write_draft_evidence(root / f"rank-{rank}", start)
    result = draft_evidence.verify_calls(root, start, "decode-graph", 1, 0, 1, 8, tp=2)
    assert result["ranks"] == 2 and len(result["rank_summaries"]) == 2
    assert result["measured_serial"] == 1
    assert result["calls_sha256"] == sha(root / "rank-0" / "draft-calls.jsonl")
    assert result["rank_summaries"][1]["calls_sha256"] == sha(root / "rank-1" / "draft-calls.jsonl")
    assert all(summary["by_phase"] == result["by_phase"] for summary in result["rank_summaries"])
    with pytest.raises(ValueError, match="Unexpected per-rank evidence for TP1"):
        draft_evidence.verify_calls(root, start, "decode-graph", 1, 0, 1, 8)
    with pytest.raises(ValueError, match="TP1 only"):
        draft_evidence.verify_versioned(root, start, "decode-graph", 1, 0, 1, 8, version=2, tp=2)
    write_draft_evidence(root / "rank-1", start, measured_extra=1)
    with pytest.raises(ValueError, match="Inconsistent per-rank DSpark verification"):
        draft_evidence.verify_calls(root, start, "decode-graph", 1, 0, 1, 8, tp=2)
    incomplete = tmp_path / "incomplete"
    incomplete.mkdir()
    save(incomplete / "draft-phase.json", dict(start_id=start, phase="measured-0"))
    write_draft_evidence(incomplete / "rank-0", start)
    with pytest.raises(ValueError, match="Incomplete per-rank"):
        draft_evidence.verify_calls(incomplete, start, "decode-graph", 1, 0, 1, 8, tp=2)


def test_observe_drains_all_ranks(tmp_path):
    root = tmp_path / "evidence"
    root.mkdir()
    phase = "measured-0"
    owner = "owner"
    save_rows(
        root / obs.SCHEDULE,
        [
            dict(phase=phase, seq=0, returned=False, slots=[dict(owner_sha256=owner, admitted=True)]),
            dict(
                phase=phase,
                seq=0,
                returned=True,
                slots=[dict(owner_sha256=owner, retired=False, finish="length")],
            ),
        ],
    )
    for rank in range(2):
        directory = root / f"rank-{rank}"
        directory.mkdir()
        save_rows(directory / obs.WORKER, [dict(phase=phase, seq=0)])
        save_rows(directory / "draft-calls.jsonl", [dict(phase=phase, seq=0)])
    assert obs._drained(root, phase)
    assert obs.wait_for_returns(root, phase, timeout=0) is None
    save_rows(root / "rank-1" / obs.WORKER, [dict(phase="recovery", seq=0)])
    assert obs._drained(root, phase) is False
    with pytest.raises(ValueError, match="Incomplete DSpark returns"):
        obs.wait_for_returns(root, phase, timeout=0)


def test_route_recorder_accepts_per_rank_output(monkeypatch, tmp_path):
    from contextlib import contextmanager

    from vllm_cdna2.models.inkling2_mini import verifier_routes

    root = tmp_path / "evidence"
    root.mkdir()
    start = "start"
    save(root / obs.MARKER, dict(version=3, start_id=start, smoke=False))
    save(root / verifier_routes.FLAG, dict(start_sha256=digest(start)))
    buffer = NS(shape=(48, 16, 8), fills=[])
    buffer.fill_ = lambda value: buffer.fills.append(value)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        NS(
            int32="torch.int32",
            full=lambda shape, value, **kwargs: buffer if (shape, value) == ((48, 16, 8), -1) else None,
        ),
    )

    @contextmanager
    def fake_capture(layers, captured, *, both=False):
        assert captured is buffer and both
        yield lambda mask: [{"experts_by_rows": [0] * 16} for _ in range(16)]

    monkeypatch.setattr(verifier_routes, "capture_routes", fake_capture)
    layers = [NS(mlp=NS(gate=NS(weight=NS(device="cpu"))))]
    tp1 = verifier_routes.RouteRecorder(layers, root)
    assert tp1.path == root / verifier_routes.FILE
    output = root / "rank-1"
    output.mkdir()
    recorder = verifier_routes.RouteRecorder(layers, root, output=output)
    assert recorder.path == output / verifier_routes.FILE
    row = dict(
        seq=0,
        phase="measured-0",
        start_sha256=digest(start),
        slots=[dict(incoming=7, width=8), dict(incoming=7, width=8)],
    )
    batch = NS(num_tokens=16, num_tokens_after_padding=16, has_prefill=False, decode_graph_eligible=True)
    recorder.record(row, batch)
    assert len(rows(output / verifier_routes.FILE)) == 1
    assert not (root / verifier_routes.FILE).exists()
    assert buffer.fills == [-1]
    tp1.stack.close()
    recorder.stack.close()


def test_admission():
    params = dict(
        bench.SAMPLING,
        min_tokens=0,
        bad_words=[],
        logit_bias=None,
        watermarking=None,
        trace_decode_token_ids=None,
        allowed_token_ids=None,
        thinking_token_budget=None,
        structured_outputs=None,
    )
    joint.validate_sampling(NS(**params))
    joint.validate_sampling(NS(**dict(params, top_k=0, seed=123, ignore_eos=True)))
    for key, bad in (
        ("temperature", 0.0),
        ("temperature", float("nan")),
        ("top_p", 0.9),
        ("top_k", 10),
        ("min_p", 0.1),
        ("repetition_penalty", 1.1),
        ("presence_penalty", 1),
        ("frequency_penalty", 1),
        ("min_tokens", 2),
        ("bad_words", ["x"]),
        ("logit_bias", {1: 2}),
        ("allowed_token_ids", [1]),
        ("watermarking", True),
        ("thinking_token_budget", 0),
        ("structured_outputs", object()),
        ("trace_decode_token_ids", [2]),
    ):
        with pytest.raises(ValueError, match=key):
            joint.validate_sampling(NS(**dict(params, **{key: bad})))


def test_packed_mini_still_requires_fixed_width(monkeypatch):
    from tests.helpers.mini_batch_schedule import SCHEDULE

    enable(monkeypatch, "bf16", "greedy")
    spec = draft("greedy")
    joint.validate_draft(spec, (5, 23, 41, 48))
    spec.num_speculative_tokens_per_batch_size = SCHEDULE
    with pytest.raises(ValueError, match="fixed width"):
        joint.validate_draft(spec, (5, 23, 41, 48))


def test_fail_closed(monkeypatch):
    assert joint.ARM is None
    with pytest.raises(ValueError):
        joint.settings()
    enable(monkeypatch, "int8", "probabilistic")
    for key, value in (
        ("draft_sample_method", "greedy"),
        ("rejection_sample_method", "synthetic"),
        ("use_local_argmax_reduction", True),
        ("dspark_draft_topk", 128),
        ("kv_cache_dtype", "fp8"),
        ("num_speculative_tokens_per_batch_size", [(1, 4, 4)]),
        ("custom_method", "other"),
        ("prefill_context_kv_only", True),
    ):
        spec = draft("probabilistic")
        setattr(spec, key, value)
        with pytest.raises(ValueError):
            joint.validate_draft(spec, (5, 23, 41, 48))
    monkeypatch.delenv("VLLM_CDNA2_MINI_INT8_KV")
    with pytest.raises(ValueError):
        joint.settings()
    with pytest.raises(ValueError):
        serve.mini_dspark_command("other", 4096)
    with pytest.raises(ValueError):
        serve.mini_dspark_command("greedy", 1048576)


@pytest.mark.parametrize("sampler", ["greedy", "probabilistic"])
@pytest.mark.parametrize("tp", [1, 2])
def test_mini_dspark_command_tp(sampler, tp):
    argv = serve.mini_dspark_command(sampler, 4096, tp=tp)
    assert argv[argv.index("--tensor-parallel-size") + 1] == str(tp)
    assert "--disable-custom-all-reduce" in argv
    assert "--no-enable-prefix-caching" in argv and "--enable-prefix-caching" not in argv
    assert argv[argv.index("--kv-cache-dtype") + 1] == "bfloat16"
    spec = json.loads(argv[argv.index("--speculative-config") + 1])
    assert spec["draft_sample_method"] == sampler
    assert spec["rejection_sample_method"] == "standard"
    assert spec["use_local_argmax_reduction"] is False
    assert spec["kv_cache_dtype"] == "bfloat16"
    assert spec["attention_backend"] == "TRITON_ATTN"
    config = json.loads(argv[argv.index("--compilation-config") + 1])
    assert config["mode"] == 0
    assert config["cudagraph_mode"] == "FULL_DECODE_ONLY"
    assert config["decode_cudagraph_capture_request_sizes"] == [1, 2, 3, 4]
    assert config["prefill_cudagraph_capture_token_sizes"] == []


@pytest.mark.parametrize("bundled", [False, True])
def test_mini_dspark_command_tp1_default(bundled):
    assert serve.mini_dspark_command("greedy", 4096, bundled=bundled) == serve.mini_dspark_command(
        "greedy", 4096, bundled=bundled, tp=1
    )
    argv = serve.mini_dspark_command("greedy", 4096, bundled=bundled)
    assert argv[argv.index("--tensor-parallel-size") + 1] == "1"


@pytest.mark.parametrize("tp", [0, 3, 4, 8, 16, True, "4", None])
def test_mini_dspark_command_rejects_tp(tp):
    with pytest.raises(ValueError, match="TP1 or TP2"):
        serve.mini_dspark_command("greedy", 4096, tp=tp)


def test_mini_dspark_command_rejects_long_tp():
    with pytest.raises(ValueError, match="4096-token profile"):
        serve.mini_dspark_command("greedy", serve.MINI_256K, tp=2)


@pytest.mark.parametrize("width", joint.WIDTHS)
def test_dispatch_only_full_decode(monkeypatch, width):
    md = NS(
        max_query_len=8,
        num_actual_tokens=width,
        query_start_loc=NS(shape=(width // 8 + 1,)),
        seq_lens=NS(shape=(width // 8,)),
    )
    ctx = NS(attn_metadata={"owner": md}, cudagraph_runtime_mode=NS(name="FULL"))
    assert verifier_dispatch.eligible(ctx, width) == (width <= 16)
    monkeypatch.setitem(
        sys.modules,
        "vllm.forward_context",
        NS(get_forward_context=lambda: ctx, is_forward_context_available=lambda: True),
    )
    dispatch = verifier_dispatch.Dispatch(joint.TABLE)
    dispatch.widths = joint.WIDTHS
    dispatch.enable_serving(joint.TABLE, joint.WIDTHS)
    with dispatch.target(width):
        assert dispatch.expert(width, True) == "packed_both"
        assert dispatch.expert(width, False) == "control"
    md.is_prefill = True
    with dispatch.target(width):
        assert dispatch.expert(width, True) == "control"
    dispatch.flush()
    assert dispatch.directory is None


def test_live_proof(tmp_path):
    directory = tmp_path / "evidence"
    cfg = dict(target="int8", sampler="probabilistic", site_sha256="site")
    bench.initialize(directory, cfg)
    formats = ["nvfp4"] * 20 + ["mxfp8"] * 4
    save(
        directory / "worker-0.json",
        dict(
            site_sha256="site",
            model="vllm_cdna2.models.inkling2_mini.mini",
            experts="vllm_cdna2.models.inkling2.backend.moe",
            rank=0,
            visits=[1] * 6 + [3] * 12 + [1] * 6,
            loop_passes=3,
            method="dspark",
            formats=formats,
            activation="nvfp4/mxfp8",
            mini_fusion=None,
            fusion_enabled=False,
            kv="int8_full_bf16_sliding",
            kv_scale="fp32_per_token_head",
            vllm=runtime()["vllm"],
        ),
    )
    save(
        directory / "verifier-dispatch.json",
        dict(table=digest(joint.TABLE), keys=sorted("expert/" + k for k in joint.TABLE["expert"])),
    )
    save(directory / "draft.json", dspark.expected_dispatch())
    receipt = dict(
        target="int8",
        sampler="probabilistic",
        rejection="standard",
        layout=joint.layout("int8"),
        bound=dict(full=8, local=40, conv=48, draft=3),
        logits_shape=[4, 7, 200058],
    )
    save(directory / "joint.json", receipt)
    bench.check(directory, cfg, formats)
    for change in (dict(logits_shape=None), dict(target="bf16"), dict(bound={}), dict(sampler="greedy")):
        save(directory / "joint.json", dict(receipt, **change))
        with pytest.raises(ValueError):
            bench.check(directory, cfg, formats)


def test_sampled_bodies_and_overlap(monkeypatch):
    import contextlib
    from threading import Barrier

    prompts = [[5] * 16384 + [i] * 32 for i in range(4)]
    items = [dict(input_ids=p, max_tokens=256) for p in prompts]
    sync = Barrier(4, timeout=3)

    def reply(req, timeout):
        data = json.loads(req.data)
        assert data["stream"] and data["ignore_eos"] and data["seed"] == 31
        assert all(data[k] == v for k, v in bench.SAMPLING.items())

        def event(obj):
            return b"data: " + json.dumps(obj).encode() + b"\n"

        def stream():
            yield event(dict(choices=[dict(index=0, prompt_token_ids=data["prompt"], token_ids=[8])]))
            sync.wait()
            yield event(dict(choices=[dict(index=0, token_ids=[7] * 255, finish_reason="length")]))
            yield event(
                dict(
                    usage=dict(
                        prompt_tokens=16416,
                        completion_tokens=256,
                        prompt_tokens_details=dict(cached_tokens=16384),
                    )
                )
            )
            yield b"data: [DONE]\n"

        return contextlib.nullcontext(stream())

    monkeypatch.setattr(bench.urllib.request, "urlopen", reply)
    assert len(bench.batch(items, 31, hits=16384)) == 4
    assert not bench.request(items[0], 31)["ignore_eos"]
    for invalid in (items[:2], items[:3], items[:1] * 4):
        with pytest.raises(ValueError):
            bench.batch(invalid, 31, hits=16384)


@pytest.mark.parametrize("bad", [None, "preempt", "serial", "replay", "miss"])
def test_measure_shared_history(tmp_path, monkeypatch, bad):
    directory = tmp_path / "evidence"
    bench.initialize(directory, dict(length=joint.LONG))
    items = [dict(input_ids=[1] * 262144 + [i] * 32, max_tokens=256) for i in range(4)]

    def fake_batch(requests, seed, hits, probe):
        marker = read(directory / "draft-phase.json")
        start = marker["start_id"]
        phase = marker["phase"]
        # C4 verifications followed by the K=0 terminal store. Populate
        # the observer logs so the real drain check must succeed as well.
        fingerprints = [digest(x["input_ids"]) for x in requests]
        for seq, steps in enumerate([7] * 32 + [0]):
            common = dict(start_sha256=digest(start), phase=phase, seq=seq)
            n = 1 if bad == "serial" else len(requests)
            slots = [
                dict(
                    owner_sha256=digest(i),
                    prompt_sha256=fingerprints[i],
                    computed=hits + min(seq * 8, 255) if bad != "miss" else 0,
                    admitted=seq == 0,
                    width=8,
                    incoming=7,
                    slot=i,
                )
                for i, x in enumerate(requests)
            ]
            append(
                directory / "draft-schedule.jsonl",
                dict(
                    common,
                    returned=False,
                    slots=slots,
                    configured_steps=7,
                    skip_drafts=not steps,
                    preempted=bad == "preempt",
                ),
            )
            count = 8 if seq < 31 else 7 if steps else 1
            append(
                directory / "draft-schedule.jsonl",
                dict(
                    common,
                    returned=True,
                    slots=[
                        dict(
                            slot,
                            retired=False,
                            finish="length" if not steps else None,
                            sampled=count,
                            output_tokens=min(8 * (seq + 1), 255) if steps else 256,
                            emitted_sha256=digest([8] * count),
                        )
                        for slot in slots
                    ],
                ),
            )
            mode = "decode-graph" if steps else None
            append(
                directory / "draft-worker.jsonl",
                dict(
                    common,
                    execution=mode,
                    slots=slots[:n],
                    replays=int(bad != "replay" and steps > 0),
                    graph_reqs=n if steps else 0,
                    requested_steps=steps,
                    generations=0,
                    storage=[] if steps else [[0, 8 * n]],
                ),
            )
            append(
                directory / "draft-calls.jsonl",
                dict(
                    marker,
                    seq=seq,
                    execution=mode,
                    requested_steps=steps,
                    speculator="MiniDSparkSpeculator",
                    query_width=8,
                    num_reqs=n,
                    scheduled=[8] * n,
                    is_prefilling=[False] * n,
                    has_prefill=False,
                    draft_tokens=7 * n,
                    width=8 * n,
                    padded=8 * n,
                    decode_graph_eligible=True,
                ),
            )
        return [
            dict(
                prompt_token_ids=x["input_ids"],
                output_token_ids=[8] * 256,
                start=1.0,
                first=2.0,
                last=4.0,
                end=5.0,
                completion_tokens=256,
                finish="length",
            )
            for x in requests
        ]

    monkeypatch.setattr(bench, "batch", fake_batch)
    if bad:
        with pytest.raises(ValueError):
            bench.measure(directory, 1, items, 7, hits=262144)
    else:
        report = bench.measure(directory, 1, items, 7, hits=262144)
        assert report["aggregate_tps"] == 256 and len(report["requests"]) == 4
        with pytest.raises(ValueError, match="fresh"):
            bench.measure(directory, 1, items, 7, hits=262144)
