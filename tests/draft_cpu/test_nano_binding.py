"""Exercise the vLLM boundary with CPU stand-ins and real HF config parsing."""

import importlib
import json
import sys
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
import torch
from transformers import AutoConfig
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from vllm_cdna2.models import mistral5_nano as cdna2_nano
from vllm_cdna2.models.mistral5_nano import layout, model, weights


@pytest.fixture
def binding(monkeypatch):
    # Provide only the external names imported by the adapter. The companion
    # audit checks them against the pinned vLLM source independently.
    modules = {}

    def provide(name, **values):
        mod = ModuleType("vllm" + name)
        vars(mod).update(values)
        modules[mod.__name__] = mod

    def base(name):
        return type(name, (), {})

    provide("", ModelRegistry=Mock())
    provide(".distributed.communication_op", tensor_model_parallel_all_reduce=Mock())
    provide(
        ".distributed.parallel_state",
        get_tensor_model_parallel_rank=lambda: 0,
        get_tensor_model_parallel_world_size=lambda: 1,
    )
    provide(".forward_context", get_forward_context=lambda: NS(attn_metadata=None))
    provide(".model_executor.layers.attention_layer_base", AttentionLayerBase=base("AttentionLayerBase"))
    provide(".model_executor.layers.mamba.abstract", MambaBase=base("MambaBase"))
    provide(
        ".model_executor.layers.mamba.mamba_utils",
        MambaStateCopyFuncCalculator=Mock(),
        is_conv_state_dim_first=lambda: False,
    )
    provide(
        ".model_executor.models.interfaces", HasInnerState=base("HasInnerState"), IsHybrid=base("IsHybrid")
    )
    provide(
        ".v1.attention.backend",
        AttentionBackend=base("AttentionBackend"),
        AttentionImplBase=base("AttentionImplBase"),
        AttentionMetadataBuilder=base("Metadata"),
        MultipleOf=int,
    )
    provide(".v1.attention.backends.registry", MambaAttentionBackendEnum=NS(GDN_ATTN="gdn"))
    provide(".v1.core.single_type_kv_cache_manager", FullAttentionManager=NS(layer_config=lambda x: x))
    provide(".v1.kv_cache_interface", AttentionSpec=NS)
    provide(".v1.kv_cache_layout", KVCacheLayout=NS(BLHNC="BLHNC"))
    provide(".v1.worker.gpu.spec_decode.mtp.config", MTPSpeculatorConfig=base("MTPSpeculatorConfig"))
    provide(".v1.worker.gpu.spec_decode.speculator_config", register_speculative_method=Mock())
    for name, mod in modules.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(torch.version, "hip", "test")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *_: NS(gcnArchName="gfx90a:sramecc+"))
    monkeypatch.setattr("vllm_cdna2.runtime.check_version", Mock())
    monkeypatch.setattr(CONFIG_MAPPING, "_extra_content", CONFIG_MAPPING._extra_content.copy())
    api = importlib.import_module("vllm_cdna2.models.mistral5_nano.integration")
    monkeypatch.setattr(api, "Bank", lambda device, *args: weights.Bank("cpu", *args))
    try:
        yield api
    finally:
        cdna2_nano._install.cache_clear()
        sys.modules.pop(api.__name__, None)
        del cdna2_nano.integration


def cfg(depth):
    return NS(
        model_config=NS(enforce_eager=True, dtype=torch.bfloat16),
        parallel_config=NS(
            pipeline_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            enable_expert_parallel=False,
        ),
        cache_config=NS(enable_prefix_caching=False, use_replayssm=False, block_size=16),
        num_speculative_tokens=depth,
        device_config=NS(device="cuda"),
        compilation_config=NS(static_forward_context={}),
    )


def test_opt_in_and_hf_round_trip(binding, monkeypatch, tmp_path):
    registry = sys.modules["vllm"].ModelRegistry
    monkeypatch.delenv("VLLM_CDNA2_NANO", raising=False)
    cdna2_nano.register()
    assert not registry.register_model.called
    monkeypatch.setenv("VLLM_CDNA2_NANO", "1")
    cdna2_nano.register()
    cdna2_nano.register()
    assert [c.args[0] for c in registry.register_model.call_args_list] == [layout.TARGET, layout.DRAFT]
    spec = sys.modules["vllm.v1.worker.gpu.spec_decode.speculator_config"]
    spec.register_speculative_method.assert_called_once_with(
        "cdna2_nano_mtp", "vllm_cdna2.models.mistral5_nano.integration.NanoSpeculatorConfig"
    )
    (tmp_path / "config.json").write_text(json.dumps(layout.hf_config()))
    config = AutoConfig.from_pretrained(tmp_path, local_files_only=True)
    assert config.architectures == [layout.TARGET] and config.dtype == torch.bfloat16
    from transformers import PreTrainedConfig

    probe = PreTrainedConfig(architectures=[""], model_type="dummy_cdna2_nano")
    assert binding.draft_config(probe) is probe
    draft = binding.NanoSpeculatorConfig.draft_hf_overrides(None)(config)
    assert draft.architectures == [layout.DRAFT] and draft.num_hidden_layers == 1
    assert config.num_hidden_layers == 44
    with pytest.raises(ValueError):
        binding.draft_config(NS(model_type="other"))


@pytest.mark.parametrize("depth,block", [(0, 1408), (1, 1152), (2, 1216), (3, 1280)])
def test_hybrid_cache_plan(binding, depth, block):
    c = cfg(depth)
    # Keep synthetic four-snapshot sizing coverage without enabling depth three.
    t = binding.CDNA2NanoForCausalLM
    assert t.get_mamba_state_shape_from_config(c) == ((depth + 3, 16896), (24, 64, 128))
    mbytes = (depth + 3) * 16896 * 2 + 24 * 64 * 128 * 4
    assert t.get_packed_hybrid_block_size(c, 1024, mbytes, 16) == block
    if depth == 3:
        with pytest.raises(ValueError, match="MTP depth"):
            t(vllm_config=c)
        return
    t(vllm_config=c)
    ctx = c.compilation_config.static_forward_context
    assert len(ctx) == 40
    assert sum(isinstance(layer, binding.RecurrentLayer) for layer in ctx.values()) == 32
    if depth:
        binding.CDNA2NanoMTP(vllm_config=c)
    assert len(ctx) == 40 + bool(depth)
    c.cache_config.block_size = block
    for layer in ctx.values():
        if isinstance(layer, binding.SparseLayer):
            spec = layer.get_kv_cache_config(c)
            size = 1156 if layer.is_draft_layer else 660
            assert spec.state_content_bytes == size
            layer.kv_cache = torch.zeros(2, 1, block, size, dtype=spec.dtype)
            assert layer.pool().p == block


def test_shared_embedding_precedes_mtp_and_full_logits(binding):
    c = cfg(2)
    t = binding.CDNA2NanoForCausalLM(vllm_config=c)
    d = binding.CDNA2NanoMTP(vllm_config=c)
    w = torch.arange(4100 * 4).reshape(-1, 4).to(torch.bfloat16)
    with patch.object(t.model, "load"):
        t.model.values = {"tok_embeddings.weight": w, "output.weight": w.flip(1)}
        t.load_weights([])
    d.model.embed_tokens, d.lm_head = t.model.embed_tokens, t.lm_head
    hidden = w[2:3]
    ids = torch.tensor([9])
    with patch.object(model, "draft_step", return_value=(hidden, None)) as step:
        d(ids, torch.tensor([0]), hidden)
        assert torch.equal(step.call_args.args[1], w[ids])
        assert step.call_args.args[2] is hidden
        d(None, torch.tensor([0]), hidden, inputs_embeds=hidden)
        assert step.call_args.args[1] is hidden
    logits = d.compute_logits(hidden)
    assert torch.equal(logits, t.compute_logits(hidden))
    assert torch.equal(logits, hidden.float() @ w.flip(1).float().T)


def test_target_freezes_petit_layout_before_loading(binding, monkeypatch):
    monkeypatch.setenv("VLLM_CDNA2_NANO_4K", "1")
    monkeypatch.setenv("VLLM_CDNA2_NANO_PETIT_W1", "8")
    monkeypatch.setenv("VLLM_CDNA2_NANO_PETIT_W2", "32")
    c = cfg(1)
    c.model_config.max_model_len = 4096
    c.scheduler_config = NS(max_num_batched_tokens=512, max_num_seqs=2)
    target = binding.CDNA2NanoForCausalLM(vllm_config=c)
    assert binding.CDNA2NanoMTP(vllm_config=c).model.tiles == (0, 0)
    monkeypatch.setenv("VLLM_CDNA2_NANO_PETIT_W1", "0")
    assert target.model.tiles == (8, 32)
    monkeypatch.setenv("VLLM_CDNA2_NANO_4K", "0")
    with pytest.raises(ValueError, match="ordered Nano"):
        binding.CDNA2NanoForCausalLM(vllm_config=cfg(0))


def test_4k_candidate_scope(binding, monkeypatch):
    monkeypatch.setenv("VLLM_CDNA2_NANO_4K", "1")
    c = cfg(1)
    c.model_config.max_model_len = 4096
    c.scheduler_config = NS(max_num_batched_tokens=512, max_num_seqs=2)
    target = binding.CDNA2NanoForCausalLM(vllm_config=c)
    assert target.candidate and not binding.CDNA2NanoMTP(vllm_config=c).candidate
    for obj, key in [
        (c.model_config, "max_model_len"),
        (c.scheduler_config, "max_num_batched_tokens"),
        (c.scheduler_config, "max_num_seqs"),
        (c, "num_speculative_tokens"),
    ]:
        old = getattr(obj, key)
        setattr(obj, key, old + 1)
        with pytest.raises(ValueError, match="Nano 4K"):
            binding.CDNA2NanoForCausalLM(vllm_config=c)
        setattr(obj, key, old)


def test_reject_unverified_modes(binding):
    c = cfg(2)
    c.cache_config.enable_prefix_caching = True
    with pytest.raises(ValueError):
        binding.CDNA2NanoForCausalLM(vllm_config=c)
    c.cache_config.enable_prefix_caching = False
    c.model_config.enforce_eager = False
    with pytest.raises(ValueError):
        binding.CDNA2NanoForCausalLM(vllm_config=c)
    for depth in (0, 3, 4):
        with pytest.raises(ValueError):
            binding.NanoSpeculatorConfig.adapt_draft_model_config(
                NS(num_speculative_tokens=depth, draft_lm_head_quantization=None)
            )


def test_vocab_head_modes_are_opt_in_and_keep_head_weight(binding, monkeypatch):
    from vllm_cdna2.models.mistral5_nano import vocab_head

    monkeypatch.setenv("VLLM_CDNA2_NANO_4K", "0")
    weight = ((torch.arange(37 * 19).reshape(37, 19) % 7) - 3).to(torch.bfloat16)
    hidden = ((torch.arange(4 * 19).reshape(4, 19) % 5) - 2).float().add(0.25).to(torch.bfloat16)
    expected = torch.cat(
        [torch.nn.functional.linear(hidden.float(), tile.float()) for tile in weight.split(4096)], -1
    )
    for mode in (vocab_head.OFF, vocab_head.CACHED_FP32):
        monkeypatch.setenv(vocab_head.FLAG, mode)
        c = cfg(1 if mode == vocab_head.OFF else 0)
        target = binding.CDNA2NanoForCausalLM(vllm_config=c)
        draft = binding.CDNA2NanoMTP(vllm_config=c)
        with patch.object(target.model, "load"):
            target.model.values = {"tok_embeddings.weight": weight, "output.weight": weight}
            target.load_weights([])
        assert target.vocab_head_mode == mode and draft.vocab_head_mode == mode
        pointer = target.lm_head.weight.data_ptr()
        assert torch.equal(target._logits(hidden).view(torch.int32), expected.view(torch.int32))
        assert target.lm_head.weight.data_ptr() == pointer
        assert torch.equal(target.lm_head.weight, weight)
        assert "vllm_cdna2.models.mistral5_nano.vocab_head_kernel" not in sys.modules
        if mode == vocab_head.OFF:
            assert not hasattr(target.lm_head, vocab_head.CACHE_ATTR)
        else:
            assert mode == vocab_head.CACHED_FP32
            assert vocab_head.CACHE_ATTR in target.lm_head._buffers
            assert vocab_head.CACHE_ATTR not in target.lm_head.state_dict()
            assert getattr(target.lm_head, vocab_head.CACHE_ATTR).dtype == torch.float32
            draft.lm_head = target.lm_head
            assert torch.equal(draft.compute_logits(hidden).view(torch.int32), expected.view(torch.int32))

    monkeypatch.setenv(vocab_head.FLAG, "off")
    off = binding.CDNA2NanoForCausalLM(vllm_config=cfg(0))
    with (
        patch.object(vocab_head, "prepare", side_effect=AssertionError("off called prepare")),
        patch.object(off.model, "load"),
    ):
        off.model.values = {"tok_embeddings.weight": weight, "output.weight": weight}
        off.load_weights([])
    assert not hasattr(off.lm_head, vocab_head.CACHE_ATTR)
    assert torch.equal(off._logits(hidden).view(torch.int32), expected.view(torch.int32))


def test_vocab_head_invalid_flag_and_memory_failure_fail_before_cache(binding, monkeypatch):
    from vllm_cdna2.models.mistral5_nano import vocab_head

    monkeypatch.setenv("VLLM_CDNA2_NANO_4K", "0")
    monkeypatch.setattr(
        binding, "Bank", lambda *args, **kwargs: pytest.fail("Bank allocated before validation")
    )
    for bad in ("both", "tiled_bf16", "tiled"):
        monkeypatch.setenv(vocab_head.FLAG, bad)
        with pytest.raises(ValueError, match=vocab_head.FLAG):
            binding.CDNA2NanoForCausalLM(vllm_config=cfg(0))
        assert "vllm_cdna2.models.mistral5_nano.vocab_head_kernel" not in sys.modules

    monkeypatch.setattr(binding, "Bank", lambda device, *args: weights.Bank("cpu", *args))
    monkeypatch.setenv(vocab_head.FLAG, vocab_head.CACHED_FP32)
    weight = torch.randn(23, 13).bfloat16()
    original = weight.clone()
    monkeypatch.setattr(vocab_head, "device_free_bytes", lambda tensor: 0)
    target = binding.CDNA2NanoForCausalLM(vllm_config=cfg(0))
    with patch.object(target.model, "load"):
        target.model.values = {"tok_embeddings.weight": weight, "output.weight": weight}
        with pytest.raises(MemoryError, match=str(vocab_head.cache_bytes((23, 13)))):
            target.load_weights([])
    assert not hasattr(target.lm_head, vocab_head.CACHE_ATTR)
    assert torch.equal(target.lm_head.weight, original)
