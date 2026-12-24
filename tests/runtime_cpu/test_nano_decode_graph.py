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
        ("true", "1", 0, False, "0"),
        ("", "1", 0, False, "0"),
        ("1", "1", 0, True, "1"),
        ("0", "1", 0, True, "1"),
        ("0", "0", 0, False, "1"),
        ("0", "1", 1, False, "1"),
        ("0", "1", 0, False, "true"),
    ],
)
def test_decode_graph_contract(monkeypatch, flag, base, depth, valid, prefill, nano):
    api, cfg = nano
    cfg.num_speculative_tokens = depth
    monkeypatch.setenv("VLLM_CDNA2_NANO_4K", base)
    monkeypatch.setenv("VLLM_CDNA2_NANO_PREFILL_4K", prefill)
    key = "VLLM_CDNA2_NANO_GRAPH_4K"
    if flag is None:
        monkeypatch.delenv(key, raising=False)
    else:
        monkeypatch.setenv(key, flag)
    if not valid:
        with pytest.raises(ValueError, match="Nano graph|NANO_GRAPH|Nano prefill|NANO_PREFILL"):
            api.CDNA2NanoForCausalLM(vllm_config=cfg)
        return
    target = api.CDNA2NanoForCausalLM(vllm_config=cfg)
    if flag == "1":
        assert target.decode_graph.replay_count == 0 and target.decode_graph.max_rows == 1
    else:
        assert target.decode_graph is None


@pytest.fixture
def nano(monkeypatch):
    from vllm_cdna2.models.mistral5_nano import integration as api

    for key in ("C4", "C4_REFERENCE", "FUSION", "GRAPH_WRITER"):
        monkeypatch.delenv("VLLM_CDNA2_NANO_" + key, raising=False)
    monkeypatch.setattr(api, "get_tensor_model_parallel_world_size", lambda: 1)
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
        num_speculative_tokens=0,
        scheduler_config=NS(max_num_batched_tokens=512, max_num_seqs=2),
        device_config=NS(device="cuda"),
        compilation_config=NS(static_forward_context={}),
    )
    return api, cfg


@pytest.mark.parametrize(
    "override",
    [
        {},
        {"C4": "0"},
        {"C4": "yes"},
        {"4K": "0"},
        {"GRAPH_4K": "bad"},
        {"GRAPH_4K": "0"},
        {"FUSION": "4=test"},
        {"PETIT_W1": "8"},
        {"PETIT_W2": "32"},
        {"slots": 2},
        {"slots": 3},
        {"slots": 5},
        {"depth": 1},
        {"tokens": 513},
    ],
)
def test_c4_requires_four_slot_target(monkeypatch, nano, override):
    api, cfg = nano
    cfg.scheduler_config.max_num_seqs = override.get("slots", 4)
    cfg.scheduler_config.max_num_batched_tokens = override.get("tokens", 512)
    cfg.num_speculative_tokens = override.get("depth", 0)
    for key in ("4K", "C4", "GRAPH_4K", "PREFILL_4K", "FUSION"):
        monkeypatch.setenv("VLLM_CDNA2_NANO_" + key, override.get(key, "off" if key == "FUSION" else "1"))
    for key in ("PETIT_W1", "PETIT_W2"):
        monkeypatch.setenv("VLLM_CDNA2_NANO_" + key, override.get(key, "0"))
    if override:
        with pytest.raises(ValueError, match="C4|Nano 4K|NANO_GRAPH_4K|NANO_FUSION"):
            api.CDNA2NanoForCausalLM(vllm_config=cfg)
    else:
        target = api.CDNA2NanoForCausalLM(vllm_config=cfg)
        assert target.decode_graph.max_rows == 4 and target.prefill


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


@pytest.mark.parametrize(
    "reference,graph,c4,valid",
    [("1", "0", "1", True), ("1", "1", "1", False), ("1", "0", "0", False), ("yes", "0", "1", False)],
)
def test_unfused_reference_opt_in(monkeypatch, nano, reference, graph, c4, valid):
    api, cfg = nano
    cfg.scheduler_config.max_num_seqs = 4
    cfg.scheduler_config.max_num_batched_tokens = 512
    cfg.num_speculative_tokens = 0
    for k, v in dict(C4=c4, GRAPH_4K=graph, C4_REFERENCE=reference, FUSION="off", PREFILL_4K="1").items():
        monkeypatch.setenv("VLLM_CDNA2_NANO_" + k, v)
    monkeypatch.setenv("VLLM_CDNA2_NANO_4K", "1")
    if valid:
        target = api.CDNA2NanoForCausalLM(vllm_config=cfg)
        assert target.decode_graph is None and target.prefill
    else:
        with pytest.raises(ValueError, match="C4"):
            api.CDNA2NanoForCausalLM(vllm_config=cfg)
