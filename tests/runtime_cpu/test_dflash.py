"""Exercise vLLM's real DFlash2 CPU methods without constructing a device worker."""

from types import SimpleNamespace as NS

import torch
from torch import nn
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.models.qwen3_dflash2 import DFlash2Qwen3Model
from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator
from vllm.v1.worker.gpu.spec_decode.speculator_config import (
    get_speculator_config_class,
    register_speculative_method,
)

from vllm_cdna2.models.inkling2_mini.dflash import METHOD, PADDED, VOCAB
from vllm_cdna2.models.inkling2_mini.dflash_config import MiniDFlashConfig
from vllm_cdna2.models.inkling2_mini.dflash_worker import MiniDFlashSpeculator


def test_mini_draft_registry():
    register_speculative_method(METHOD, "vllm_cdna2.models.inkling2_mini.dflash_config.MiniDFlashConfig")
    spec = NS(custom_method=METHOD, method="dflash", num_speculative_tokens=7, draft_model_config=None)
    cls = get_speculator_config_class(spec)
    assert cls is MiniDFlashConfig and cls(spec).num_query_tokens == 8
    assert cls.speculator_class == "vllm_cdna2.models.inkling2_mini.dflash_worker.MiniDFlashSpeculator"


def test_stock_draft_share_and_candidate_ranking(monkeypatch):
    monkeypatch.delenv("VLLM_CDNA2_EVIDENCE_DIR", raising=False)
    head = NS(tp_size=1, shard_indices=NS(num_org_vocab_padding=0, org_vocab_start_index=0))
    table = nn.Embedding(5, 4)
    norm = nn.RMSNorm(4, eps=1e-6)
    with torch.no_grad():
        norm.weight.copy_(torch.tensor([2.0, 1.0, 0.5, 0.25]))
    target = NS(
        lm_head=head,
        model=NS(embed_tokens=table, embed_norm=norm, aux_hidden_state_layers=(6, 24, 42, 49)),
        text_config=NS(num_layer_visits=48, vocab_size=VOCAB, padded_vocab_size=PADDED),
    )
    inner = object.__new__(DFlash2Qwen3Model)
    nn.Module.__init__(inner)
    inner.embed_tokens = table
    # Stock 0.36 casts lookup results to the mask dtype even for shared embeddings.
    inner.mask_embedding = nn.Parameter(table.weight.new_zeros(table.embedding_dim), requires_grad=False)
    inner.has_separate_mask_embedding = False
    inner.input_embedding_scale = 2.0
    conf = dict(
        block_size=8,
        mask_token_id=200056,
        target_layer_ids=[5, 23, 41, 48],
        conv_group_size=16,
        selector_top_k=16,
        selector_rank=256,
        conv_kernel_size=2,
        selector_softcap_mode="after_correction",
        final_logit_softcapping=30.0,
    )
    processor = object.__new__(LogitsProcessor)
    nn.Module.__init__(processor)
    processor.scale = 1.0
    processor._apply_head = lambda head, hidden, bias: hidden.clone()
    draft = NS(
        config=NS(vocab_size=PADDED, dflash_config=conf),
        model=inner,
        lm_head=head,
        candidate_logits_processor=processor,
    )
    monkeypatch.setattr(DFlash2Speculator, "load_draft_model", lambda *args: draft)
    speculator = object.__new__(MiniDFlashSpeculator)
    speculator.model = speculator.load_draft_model(target, set())
    tokens = torch.tensor([0, 2, 2, 2])
    assert torch.equal(inner.embed_input_ids(tokens), norm(table(tokens)) * 2.0)
    logits = torch.arange(PADDED, dtype=torch.float32)[None]
    ids, values = processor.get_top_k_tokens(head, logits, 16)
    assert ids.max().item() == VOCAB - 1 and values.max().item() == VOCAB - 1
    speculator.input_buffers = NS(input_ids=torch.tensor([3] * 8))
    speculator.num_query_per_req = 8
    inner.candidate_selector = lambda ids, unary, hidden, anchors: unary + anchors.float()
    unary = torch.arange(16).float()[None]
    scores = speculator._score_candidates(ids, unary, None)
    assert torch.equal(scores, 30 * torch.tanh((unary + 3) / 30))
