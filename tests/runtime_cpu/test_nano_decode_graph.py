"""Pinned vLLM binding and device-free compilation for M2.4."""

from types import SimpleNamespace as NS

import pytest
import torch


@pytest.mark.parametrize(
    "flag,base,depth,valid,prefill",
    [
        (None, "1", 0, True, "0"),
        ("0", "0", 0, True, "0"),
        ("1", "1", 0, True, "0"),
        ("1", "0", 0, False, "0"),
        ("1", "1", 1, False, "0"),
        ("0", "1", 2, True, "0"),
        ("1", "1", 2, False, "0"),
        ("0", "1", 2, False, "1"),
        ("true", "1", 0, False, "0"),
        ("", "1", 0, False, "0"),
        ("1", "1", 0, True, "1"),
        ("0", "1", 0, True, "1"),
        ("0", "0", 0, False, "1"),
        ("0", "1", 1, False, "1"),
        ("0", "1", 0, False, "true"),
    ],
)
def test_decode_graph_contract(monkeypatch, flag, base, depth, valid, prefill):
    if depth == 2:
        monkeypatch.setenv("VLLM_CDNA2_NANO_MTP_DEPTH", str(depth))
    else:
        monkeypatch.delenv("VLLM_CDNA2_NANO_MTP_DEPTH", raising=False)
    check_binding(monkeypatch, flag, base, depth, valid, prefill)


@pytest.mark.parametrize("flag,depth", [(None, 2), ("3", 2), ("1", 1), ("2", 0), ("bad", 3), ("3", 3)])
def test_deep_mtp_requires_exact_opt_in(monkeypatch, flag, depth):
    key = "VLLM_CDNA2_NANO_MTP_DEPTH"
    if flag is None:
        monkeypatch.delenv(key, raising=False)
    else:
        monkeypatch.setenv(key, flag)
    with pytest.raises(ValueError, match="Nano 4K|MTP depth"):
        check_binding(monkeypatch, "0", "1", depth, True, "0")


def binding_config(monkeypatch, flag, base, depth, prefill, *, tp=1, slots=2):
    from vllm_cdna2.models.mistral5_nano import integration as api

    monkeypatch.setenv("VLLM_CDNA2_NANO_4K", base)
    monkeypatch.setenv("VLLM_CDNA2_NANO_PREFILL_4K", prefill)
    key = "VLLM_CDNA2_NANO_GRAPH_4K"
    if flag is None:
        monkeypatch.delenv(key, raising=False)
    else:
        monkeypatch.setenv(key, flag)
    monkeypatch.setattr(api, "get_tensor_model_parallel_world_size", lambda: tp)
    monkeypatch.setattr(api, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: NS(gcnArchName="gfx90a"))
    monkeypatch.setattr(api, "Bank", lambda *args: NS())
    cfg = NS(
        model_config=NS(enforce_eager=True, dtype=torch.bfloat16, max_model_len=4096),
        cache_config=NS(enable_prefix_caching=False, use_replayssm=False),
        parallel_config=NS(
            pipeline_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            enable_expert_parallel=False,
        ),
        num_speculative_tokens=depth,
        scheduler_config=NS(max_num_batched_tokens=512, max_num_seqs=slots, enable_chunked_prefill=True),
        device_config=NS(device="cuda"),
        compilation_config=NS(static_forward_context={}),
    )
    if tp == 2:
        cfg.model_config.max_model_len = 256
        cfg.scheduler_config = NS(max_num_batched_tokens=64, max_num_seqs=1)
    return cfg


def check_binding(monkeypatch, flag, base, depth, valid, prefill, *, verify=False, tp=1, slots=2):
    from vllm_cdna2.models.mistral5_nano import integration as api

    cfg = binding_config(monkeypatch, flag, base, depth, prefill, tp=tp, slots=slots)
    if not valid:
        with pytest.raises(ValueError, match="Nano graph|NANO_GRAPH|Nano prefill|NANO_PREFILL"):
            api.CDNA2NanoForCausalLM(vllm_config=cfg)
        return
    target = api.CDNA2NanoForCausalLM(vllm_config=cfg)
    if verify:
        assert target.decode_graph.rows == depth + 1
    elif flag == "1":
        assert target.decode_graph.replay_count == 0
        assert target.decode_graph.four is (slots == 4)
    else:
        assert target.decode_graph is None
    return target


def test_short_graph_off_and_missing_prerequisites(monkeypatch):
    key = "VLLM_CDNA2_NANO_SHORT_GRAPH"
    monkeypatch.delenv(key, raising=False)
    assert not hasattr(check_binding(monkeypatch, "1", "1", 0, True, "1"), "short_graph")
    for value in ("1", "panels", "yes", ""):
        monkeypatch.setenv(key, value)
        with pytest.raises(ValueError, match="SHORT_GRAPH"):
            check_binding(monkeypatch, "1", "1", 0, True, "1")
    monkeypatch.setenv(key, "0")
    assert not hasattr(check_binding(monkeypatch, "1", "1", 0, True, "1"), "short_graph")


def test_builder_retains_single_row_prefill():
    from vllm_cdna2.models.mistral5_nano.integration import Builder

    common = NS(
        num_actual_tokens=1,
        num_reqs=1,
        query_start_loc=torch.tensor([0, 1]),
        seq_lens=torch.tensor([513]),
        slot_mapping=torch.tensor([512]),
        block_table_tensor=torch.tensor([[0, 1, 2]]),
        max_seq_len=513,
        is_prefilling=torch.tensor([True]),
    )
    batch = Builder.build(None, 0, common)
    assert batch.is_prefilling.item() and batch.ends.item() == 513


def test_compile_graph_sparse_index():
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from vllm_cdna2.models.mistral5_nano.ops import index_config, index_options, index_scores

    signature = dict(
        Cache="*u8",
        Q="*bf16",
        Weights="*bf16",
        Table="*i32",
        Req="*i32",
        Ends="*i32",
        Scores="*fp32",
        start="i32",
        stride="i32",
        table_stride="i32",
        score_stride="i32",
    )
    compiled = triton.compile(
        ASTSource(fn=index_scores, signature=signature, constexprs=index_config(256, False)),
        target=GPUTarget("hip", "gfx90a", 64),
        options=index_options(False),
    )
    assert compiled.asm["hsaco"]


@pytest.mark.parametrize("kernel", ["wide16_expert128", "wide16_expert128_recurrent"])
def test_four_prefill_graph_is_explicit(monkeypatch, kernel):
    from vllm_cdna2.models.mistral5_nano.candidate import PREFILL_KERNEL

    monkeypatch.setenv("VLLM_CDNA2_NANO_C4_EAGER", "1")
    monkeypatch.setenv("VLLM_CDNA2_NANO_C4_GRAPH", "1")
    monkeypatch.setenv(PREFILL_KERNEL, kernel)
    target = check_binding(monkeypatch, "1", "1", 0, True, "0", slots=4)
    assert not target.prefill
    assert target.model.prefill_kernel == kernel
    with pytest.raises(ValueError, match="C4 isolation"):
        check_binding(monkeypatch, "1", "1", 0, True, "1", slots=4)
    with pytest.raises(ValueError, match="C4 isolation"):
        check_binding(monkeypatch, "1", "1", 1, True, "0", slots=4)
    with pytest.raises(ValueError, match="C4 isolation"):
        check_binding(monkeypatch, "1", "1", 0, True, "0", slots=2)
    monkeypatch.setenv("VLLM_CDNA2_NANO_C4_GRAPH", "0")
    with pytest.raises(ValueError, match="NANO_PREFILL_KERNEL"):
        check_binding(monkeypatch, "0", "1", 0, True, "0", slots=4)
    monkeypatch.setenv("VLLM_CDNA2_NANO_C4_GRAPH", "1")
    for value in ("off", None):
        if value is None:
            monkeypatch.delenv(PREFILL_KERNEL)
        else:
            monkeypatch.setenv(PREFILL_KERNEL, value)
        control = check_binding(monkeypatch, "1", "1", 0, True, "0", slots=4)
        assert not control.prefill and control.model.prefill_kernel == "off"


def test_four_slot_eager_only(monkeypatch):
    with pytest.raises(ValueError, match="Nano 4K"):
        check_binding(monkeypatch, "0", "1", 0, True, "0", slots=4)
    monkeypatch.setenv("VLLM_CDNA2_NANO_C4_EAGER", "1")
    check_binding(monkeypatch, "0", "1", 0, True, "0", slots=4)
    for graph, depth, prefill in (("1", 0, "0"), ("0", 1, "0"), ("0", 0, "1")):
        with pytest.raises(ValueError, match="C4 isolation"):
            check_binding(monkeypatch, graph, "1", depth, True, prefill, slots=4)


def test_four_slot_replay_requires_both_flags(monkeypatch):
    monkeypatch.setenv("VLLM_CDNA2_NANO_C4_GRAPH", "1")
    with pytest.raises(ValueError, match="four-slot admission"):
        check_binding(monkeypatch, "1", "1", 0, True, "0", slots=4)
    monkeypatch.setenv("VLLM_CDNA2_NANO_C4_EAGER", "1")
    check_binding(monkeypatch, "1", "1", 0, True, "0", slots=4)


def test_verification_graph_requires_depth_one_ordered_target(monkeypatch):
    monkeypatch.setenv("VLLM_CDNA2_NANO_MTP_GRAPH", "1")
    check_binding(monkeypatch, "0", "1", 1, True, "0", verify=True)
    for base, depth in (("0", 1), ("1", 0)):
        with pytest.raises(ValueError, match="MTP graph"):
            check_binding(monkeypatch, "0", base, depth, True, "0")


@pytest.mark.parametrize("name", ["DIRECT", "GROUP_SLOTS", "CAPTURE_SLOTS", "PAGE_OFFSETS", "CACHE_METADATA"])
@pytest.mark.parametrize("value", ["1", "true", ""])
def test_retired_switch_fails_closed(monkeypatch, name, value):
    monkeypatch.setenv("VLLM_CDNA2_NANO_MTP_GRAPH", "1")
    monkeypatch.setenv("VLLM_CDNA2_NANO_MTP_DEPTH", "2")
    monkeypatch.setenv("VLLM_CDNA2_NANO_MTP_BATCH_GDP", "1")
    key = "VLLM_CDNA2_NANO_MTP_" + name
    monkeypatch.setenv(key, "0")
    check_binding(monkeypatch, "0", "1", 2, True, "0", verify=True)
    monkeypatch.setenv(key, value)
    with pytest.raises(ValueError, match="retired"):
        check_binding(monkeypatch, "0", "1", 2, True, "0", verify=True)


def test_medium_bucket_is_explicit_and_target_only(monkeypatch):
    key = "VLLM_CDNA2_NANO_GRAPH_512"
    monkeypatch.setenv(key, "1")
    check_binding(monkeypatch, "1", "1", 0, True, "0")
    check_binding(monkeypatch, "0", "1", 0, False, "0")
    monkeypatch.setenv(key, "true")
    check_binding(monkeypatch, "1", "1", 0, False, "0")


def test_metadata_reads_require_graph(monkeypatch):
    monkeypatch.setenv("VLLM_CDNA2_NANO_BATCH_READS", "1")
    check_binding(monkeypatch, "1", "1", 0, True, "0")
    check_binding(monkeypatch, "0", "1", 0, False, "0")


@pytest.mark.parametrize("depth", [1, 2])
def test_read_batching_rejects_mtp_graph(monkeypatch, depth):
    monkeypatch.setenv("VLLM_CDNA2_NANO_BATCH_READS", "1")
    monkeypatch.setenv("VLLM_CDNA2_NANO_MTP_GRAPH", "1")
    if depth == 2:
        monkeypatch.setenv("VLLM_CDNA2_NANO_MTP_DEPTH", "2")
    with pytest.raises(ValueError, match="target-only graph replay"):
        check_binding(monkeypatch, "0", "1", depth, True, "0", verify=True)


def test_tp2_verification_requires_ordered_shards_and_one_draft(monkeypatch):
    monkeypatch.setenv("VLLM_CDNA2_NANO_TP2_ORDERED", "1")
    monkeypatch.setenv("VLLM_CDNA2_NANO_TP2_ROW_W2", "1")

    def bind(depth):
        return check_binding(monkeypatch, "0", "0", depth, True, "0", tp=2)

    assert not bind(1).model.batch_mtp_gdp
    monkeypatch.setenv("VLLM_CDNA2_NANO_TP2_BATCH_VERIFY", "1")
    assert bind(1).model.batch_mtp_gdp
    with pytest.raises(ValueError, match="Batched TP2"):
        bind(0)
    for depth in (2, 3):
        with pytest.raises(ValueError, match="Nano TP2 supports"):
            bind(depth)
    monkeypatch.setenv("VLLM_CDNA2_NANO_TP2_ROW_W2", "0")
    with pytest.raises(ValueError, match="Batched TP2"):
        bind(1)


def test_zero_graph_requires_depth_one(monkeypatch):
    monkeypatch.setenv("VLLM_CDNA2_NANO_MTP_ZERO_GRAPH", "1")
    with pytest.raises(ValueError, match="K=0"):
        check_binding(monkeypatch, "1", "1", 0, True, "0")
    monkeypatch.setenv("VLLM_CDNA2_NANO_MTP_GRAPH", "1")
    target = check_binding(monkeypatch, "0", "1", 1, True, "0", verify=True)
    assert target.zero_graph.zero and target.zero_graph.rows == 1
    assert target.decode_graph.rows == 2


@pytest.mark.parametrize("tp,depth", [(1, 1), (2, 0), (2, 1)])
def test_cached_head_requires_target_only_tp1(monkeypatch, tp, depth):
    monkeypatch.setenv("VLLM_CDNA2_NANO_VOCAB_HEAD", "cached_fp32")
    with pytest.raises(ValueError, match="TP1 without speculation"):
        check_binding(monkeypatch, "0", "0", depth, True, "0", tp=tp)


def cached_router_config(monkeypatch):
    from vllm_cdna2.models.mistral5_nano import candidate, vocab_head

    for flag in (*candidate.FUSION_FLAGS, *candidate.EXPERIMENT_FLAGS):
        monkeypatch.setenv(flag, "1")
    monkeypatch.delenv(candidate.PREFILL_KERNEL, raising=False)
    monkeypatch.setenv(vocab_head.FLAG, vocab_head.CACHED_FP32)
    return binding_config(monkeypatch, "1", "1", 0, "1")


def test_cached_router_graph_and_rollback(monkeypatch):
    from vllm_cdna2.models.mistral5_nano import integration, vocab_head

    for cached in (True, False):
        cfg = cached_router_config(monkeypatch)
        if not cached:
            monkeypatch.delenv(vocab_head.FLAG)
        target = integration.CDNA2NanoForCausalLM(vllm_config=cfg)
        assert target.vocab_head_mode == (vocab_head.CACHED_FP32 if cached else vocab_head.OFF)
        assert target.prefill and target.model.prefill_kernel == "off"
        assert target.decode_graph.rows == 1 and not target.decode_graph.four


@pytest.mark.parametrize(
    "section,key,value,reason",
    [
        ("model_config", "max_model_len", 2048, "cached head"),
        ("scheduler_config", "max_num_batched_tokens", 256, "cached head"),
        ("scheduler_config", "max_num_seqs", 1, "cached head"),
        ("scheduler_config", "max_num_seqs", 4, "valid slot count"),
        ("cache_config", "enable_prefix_caching", True, "no prefix cache"),
        (None, "kv_transfer_config", NS(), "no prefix cache"),
        (None, "num_speculative_tokens", 1, "TP1 without speculation"),
    ],
)
def test_cached_router_rejects_other_profiles(monkeypatch, section, key, value, reason):
    from vllm_cdna2.models.mistral5_nano import integration

    cfg = cached_router_config(monkeypatch)
    setattr(getattr(cfg, section) if section else cfg, key, value)
    with pytest.raises(ValueError, match=reason):
        integration.CDNA2NanoForCausalLM(vllm_config=cfg)


def test_cached_router_keeps_isolated_prefill_disabled(monkeypatch):
    from vllm_cdna2.models.mistral5_nano import candidate, integration

    cfg = cached_router_config(monkeypatch)
    monkeypatch.setenv(candidate.PREFILL_KERNEL, "wide16_expert128_qkv")
    with pytest.raises(ValueError, match="isolated ordered baseline"):
        integration.CDNA2NanoForCausalLM(vllm_config=cfg)


@pytest.mark.parametrize(
    "value,sites",
    [
        ("1", 0),
        ("panels", 80),
        ("residual", 80),
        ("stream", 80),
        ("fold", 80),
        ("gdp32", 80),
        ("narrow", 104),
    ],
)
def test_short_graph_panel_selection(monkeypatch, value, sites):
    from vllm_cdna2.models.mistral5_nano import integration, short_graph

    cfg = cached_router_config(monkeypatch)
    monkeypatch.setenv(short_graph.FLAG, value)
    target = integration.CDNA2NanoForCausalLM(vllm_config=cfg)
    assert len(target.short_graph.panel_plan) == sites
    assert target.short_graph.residual == (value in ("residual", "stream", "fold", "gdp32", "narrow"))
    assert len(target.short_graph.experts) == (28 if value in ("stream", "fold", "gdp32", "narrow") else 0)
    assert target.short_graph.fold == (value in ("fold", "gdp32", "narrow"))
    assert target.short_graph.gdp32 == (value in ("gdp32", "narrow"))
    assert target.short_graph.narrow == (value == "narrow")


def test_short_graph_does_not_enable_global_expert_stream(monkeypatch):
    from vllm_cdna2.models.mistral5_nano import candidate, integration, short_graph

    cfg = cached_router_config(monkeypatch)
    monkeypatch.setenv(short_graph.FLAG, "stream")
    monkeypatch.setenv(candidate.MXFP4_STREAM, "1")
    with pytest.raises(ValueError, match="MXFP4 stream"):
        integration.CDNA2NanoForCausalLM(vllm_config=cfg)


@pytest.mark.parametrize("value", [None, "0", "1"])
def test_prefill_signed_bound_once(monkeypatch, value):
    from vllm_cdna2.models.mistral5_nano import candidate, integration

    flag = "VLLM_CDNA2_NANO_PREFILL_SIGNED"
    monkeypatch.delenv(flag, raising=False)
    if value is not None:
        monkeypatch.setenv(flag, value)
    monkeypatch.setenv(candidate.PREFILL_KERNEL, "wide16_expert128_qkv")
    cfg = binding_config(monkeypatch, "1", "1", 0, "1", slots=1)

    from vllm_cdna2.models.mistral5_nano import signed_panels

    projectors = object()
    monkeypatch.setattr(signed_panels, "bind", lambda values: projectors)

    class Bank:
        values = {}

        def load(self, weights):
            pass

        def __getitem__(self, name):
            return torch.zeros(1, 1)

    monkeypatch.setattr(integration, "Bank", lambda *args: Bank())
    monkeypatch.setattr(candidate, "Ordered", lambda bank, *, prefill: NS(prefill=prefill))
    target = integration.CDNA2NanoForCausalLM(vllm_config=cfg)
    monkeypatch.setenv(flag, "0" if value == "1" else "1")
    target.load_weights([])
    assert getattr(target.model.ordered, "signed_panels", None) is (projectors if value == "1" else None)
    assert target.decode_graph.rows == 1 and not target.decode_graph.four


@pytest.mark.parametrize(
    "change",
    [
        "flag",
        "kernel",
        "limit",
        "chunk",
        "slots",
        "unchunked",
        "mtp",
        "prefix",
        "four",
        "tp2",
        "fusion",
        "conv",
        "index",
    ],
)
def test_prefill_signed_rejects_other_profiles(monkeypatch, change):
    from vllm_cdna2.models.mistral5_nano import candidate, integration

    cfg = binding_config(monkeypatch, "1", "1", int(change == "mtp"), "1", slots=1)
    monkeypatch.setattr(integration, "Bank", lambda *args: pytest.fail("Allocated before validation"))
    monkeypatch.setenv("VLLM_CDNA2_NANO_PREFILL_SIGNED", "true" if change == "flag" else "1")
    monkeypatch.setenv(candidate.PREFILL_KERNEL, "wide16_expert128_qkv")
    if change == "kernel":
        monkeypatch.delenv(candidate.PREFILL_KERNEL)
    if change == "limit":
        cfg.model_config.max_model_len = 2048
    if change == "chunk":
        cfg.scheduler_config.max_num_batched_tokens = 256
    if change == "slots":
        cfg.scheduler_config.max_num_seqs = 2
    if change == "unchunked":
        cfg.scheduler_config.enable_chunked_prefill = False
    if change == "prefix":
        cfg.cache_config.enable_prefix_caching = True
    if change == "four":
        cfg.scheduler_config.max_num_seqs = 4
        monkeypatch.setenv("VLLM_CDNA2_NANO_C4_EAGER", "1")
        monkeypatch.setenv("VLLM_CDNA2_NANO_C4_GRAPH", "1")
        monkeypatch.setenv("VLLM_CDNA2_NANO_PREFILL_4K", "0")
        monkeypatch.setenv(candidate.PREFILL_KERNEL, candidate.C4_RECURRENT)
    if change == "tp2":
        monkeypatch.setattr(integration, "get_tensor_model_parallel_world_size", lambda: 2)
    if change == "conv":
        monkeypatch.setenv("VLLM_CDNA2_NANO_PREFILL_CONV", "1")
    if change == "index":
        monkeypatch.setenv("VLLM_CDNA2_NANO_INDEX", "tiled")
    if change == "fusion":
        monkeypatch.setenv("VLLM_CDNA2_NANO_CONV_SILU", "1")
    with pytest.raises(ValueError, match="Nano|NANO"):
        integration.CDNA2NanoForCausalLM(vllm_config=cfg)
