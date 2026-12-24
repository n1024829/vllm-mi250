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
    from scripts.nano_cache_budget import plan

    c = cfg(depth)
    t = binding.CDNA2NanoForCausalLM(vllm_config=c)
    ctx = c.compilation_config.static_forward_context
    assert len(ctx) == 40
    assert t.get_mamba_state_shape_from_config(c) == ((depth + 3, 16896), (24, 64, 128))
    mbytes = (depth + 3) * 16896 * 2 + 24 * 64 * 128 * 4
    assert t.get_packed_hybrid_block_size(c, 1024, mbytes, 16) == block
    demand = plan([4096], depth=depth)
    assert demand["block_tokens"] == block
    assert demand["recurrent_bytes"] == 32 * (depth + 1) * mbytes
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
    assert demand["block_bytes"] == sum(
        layer.get_kv_cache_config(c).state_content_bytes * block
        for layer in ctx.values()
        if isinstance(layer, binding.SparseLayer)
    )


def test_shared_embedding_precedes_mtp_and_full_logits(binding):
    c = cfg(3)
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


@pytest.mark.parametrize("part", ["W1", "W2"])
def test_c1_finalist_excludes_tiled_experts(binding, monkeypatch, part):
    for flag in ("4K", "GRAPH_4K", "PREFILL_4K"):
        monkeypatch.setenv("VLLM_CDNA2_NANO_" + flag, "1")
    monkeypatch.setenv("VLLM_CDNA2_NANO_FINALIST", "c1")
    monkeypatch.setenv("VLLM_CDNA2_NANO_PETIT_" + part, "32")
    c = cfg(0)
    c.model_config.max_model_len = 4096
    c.scheduler_config = NS(max_num_batched_tokens=512, max_num_seqs=2)
    with pytest.raises(ValueError, match="row-major"):
        binding.CDNA2NanoForCausalLM(vllm_config=c)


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


def fusion_config(monkeypatch):
    monkeypatch.setenv("VLLM_CDNA2_NANO_4K", "1")
    monkeypatch.setenv("VLLM_CDNA2_NANO_C4", "1")
    monkeypatch.setenv("VLLM_CDNA2_NANO_FUSION", "c1=b64w1,c4=b128w2")
    c = cfg(0)
    c.model_config.max_model_len = 4096
    c.scheduler_config = NS(max_num_batched_tokens=512, max_num_seqs=4)
    return c


@pytest.mark.parametrize("change", ["off", "draft", "graph", "no_c4", "missing_slots", "too_many", "bad"])
def test_nano_fusion_scope(binding, monkeypatch, change):
    c = fusion_config(monkeypatch)
    if change == "off":
        monkeypatch.delenv("VLLM_CDNA2_NANO_4K")
    elif change == "draft":
        c.num_speculative_tokens = 1
    elif change == "graph":
        monkeypatch.setenv("VLLM_CDNA2_NANO_GRAPH_4K", "1")
    elif change == "no_c4":
        monkeypatch.delenv("VLLM_CDNA2_NANO_C4")
    elif change == "missing_slots":
        c.scheduler_config.max_num_seqs = 2
    elif change == "too_many":
        c.scheduler_config.max_num_seqs = 5
    else:
        monkeypatch.setenv("VLLM_CDNA2_NANO_C4", "yes")
    with pytest.raises(ValueError):
        binding.CDNA2NanoForCausalLM(vllm_config=c)


def test_nano_fusion_rechecks_each_forward(binding, monkeypatch):
    from vllm_cdna2.models import mistral5_nano
    from vllm_cdna2.models.mistral5_nano.ordered_fp32 import write

    c = fusion_config(monkeypatch)
    target = binding.CDNA2NanoForCausalLM(vllm_config=c)
    monkeypatch.setenv("VLLM_CDNA2_NANO_FUSION", "off")
    monkeypatch.setenv("VLLM_CDNA2_NANO_C4_REFERENCE", "1")
    c.compilation_config.static_forward_context = {}
    assert binding.CDNA2NanoForCausalLM(vllm_config=c).fusion_policy == {}
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    seen = []

    def launch(streams, update, gains, *, writer):
        seen.append(writer.name)
        return write(streams, update, gains)

    monkeypatch.setattr(mistral5_nano, "ordered_writer", NS(launch=launch), raising=False)
    monkeypatch.setitem(sys.modules, mistral5_nano.__name__ + ".ordered_writer", mistral5_nano.ordered_writer)
    gains = torch.tensor([[0.25, 0.5, 0.75], [1.0, 0.5, 1.0]])
    key = "layers.1.ffn_connection"
    # Exercise the real block and FP32 writer with synthetic residuals.
    bank = {key + ".reader.read_logit": None, "layers.1.ffn_norm.weight": None}
    target.model.values = bank
    target.model.ordered = NS(
        writer={key: gains},
        wide_read=lambda streams, *_: streams[:, 0],
        wide_write=lambda streams, update, *_: write(streams, update, gains),
    )
    monkeypatch.setattr(model, "layers", lambda: [(1, "-", False)])
    bank.update({"wide_residual_readout.read_logit": None, "norm.weight": None})
    monkeypatch.setattr(model, "ffn", lambda w, p, x: x.neg())
    for rows in (4, 3, 2, 1, 4):
        b = NS(
            table=torch.ones(rows, 1),
            requests=torch.arange(rows),
            slots=torch.arange(rows),
            ends=torch.full((rows,), 9),
            is_prefilling=torch.zeros(rows, dtype=torch.bool),
        )
        monkeypatch.setattr(target, "lookup", Mock(return_value=(None, b)))
        x = torch.arange(rows * 3072).reshape(rows, 3072).bfloat16()
        expected = write(x[:, None].expand(-1, 3, -1), -x, gains)[:, 0]
        assert torch.equal(target(None, None, inputs_embeds=x), expected)
        b.is_prefilling[-1] = True
        assert torch.equal(target(None, None, inputs_embeds=x), expected)
        b.is_prefilling[-1] = False
        b.slots[-1] = -1
        assert torch.equal(target(None, None, inputs_embeds=x), expected)
        b.slots[-1] = rows - 1
        b.is_prefilling = None
        assert torch.equal(target(None, None, inputs_embeds=x), expected)
        b.is_prefilling = torch.zeros(rows, dtype=torch.bool)
        with patch.object(torch.cuda, "is_current_stream_capturing", return_value=True):
            assert torch.equal(target(None, None, inputs_embeds=x), expected)
        if rows == 4:
            b.requests[-1] = 2
            assert torch.equal(target(None, None, inputs_embeds=x), expected)
            b.requests[-1] = 3
            b.slots[-1] = 2
            assert torch.equal(target(None, None, inputs_embeds=x), expected)
    assert seen == ["b128w2", "b64w1", "b128w2"]
    assert target.fusion_calls == {1: 1, 4: 2}


@pytest.mark.parametrize("part", ["W1", "W2"])
def test_writer_excludes_tiled_experts(binding, monkeypatch, part):
    c = fusion_config(monkeypatch)
    monkeypatch.setenv("VLLM_CDNA2_NANO_PETIT_" + part, "32")
    with pytest.raises(ValueError, match="row-major"):
        binding.CDNA2NanoForCausalLM(vllm_config=c)


def test_reject_unverified_modes(binding):
    c = cfg(3)
    c.cache_config.enable_prefix_caching = True
    with pytest.raises(ValueError):
        binding.CDNA2NanoForCausalLM(vllm_config=c)
    c.cache_config.enable_prefix_caching = False
    c.model_config.enforce_eager = False
    with pytest.raises(ValueError):
        binding.CDNA2NanoForCausalLM(vllm_config=c)
    for depth in (0, 4):
        with pytest.raises(ValueError):
            binding.NanoSpeculatorConfig.adapt_draft_model_config(
                NS(num_speculative_tokens=depth, draft_lm_head_quantization=None)
            )


@pytest.mark.parametrize(
    "graph,policy,opt_in,slots,valid",
    [
        ("1", "c1=b64w1,c4=b128w2", "1", 4, True),
        ("1", "c1=b64w1", "1", 2, True),
        ("1", "c4=b128w2", "1", 2, False),
        ("1", "c1=b64w1", "0", 4, False),
        ("1", "off", "1", 4, False),
        ("1", "off", "0", 4, True),
        ("0", "off", "0", 4, False),
        ("0", "c4=b128w2", "1", 4, False),
        ("0", "c4=b128w2", "0", 4, True),
        ("1", "c4=b128w2", "yes", 4, False),
    ],
)
def test_graph_writer_admission(binding, monkeypatch, graph, policy, opt_in, slots, valid):
    c = fusion_config(monkeypatch)
    c.scheduler_config.max_num_seqs = slots
    monkeypatch.setenv("VLLM_CDNA2_NANO_C4", str(int(slots == 4)))
    monkeypatch.setenv("VLLM_CDNA2_NANO_GRAPH_4K", graph)
    monkeypatch.setenv("VLLM_CDNA2_NANO_FUSION", policy)
    monkeypatch.setenv("VLLM_CDNA2_NANO_GRAPH_WRITER", opt_in)
    if not valid:
        with pytest.raises(ValueError, match="C4|GRAPH_WRITER"):
            binding.CDNA2NanoForCausalLM(vllm_config=c)
        return
    t = binding.CDNA2NanoForCausalLM(vllm_config=c)
    if graph == "1":
        assert t.decode_graph.writers == t.fusion_policy
        assert t.decode_graph.max_rows == (4 if slots == 4 else 1)
    else:
        assert t.decode_graph is None


@pytest.mark.parametrize("policy", ["off", "c4=b128w2"])
def test_eager_c4_control_only(binding, monkeypatch, policy):
    c = fusion_config(monkeypatch)
    monkeypatch.setenv("VLLM_CDNA2_NANO_FUSION", policy)
    monkeypatch.setenv("VLLM_CDNA2_NANO_C4_REFERENCE", "1")
    if policy == "off":
        t = binding.CDNA2NanoForCausalLM(vllm_config=c)
        assert not t.fusion_policy and t.decode_graph is None
    else:
        with pytest.raises(ValueError, match="C4_REFERENCE"):
            binding.CDNA2NanoForCausalLM(vllm_config=c)
