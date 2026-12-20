from types import SimpleNamespace as NS

import pytest
import torch
from torch import nn

from vllm_cdna2.kernels.common.reference import reference
from vllm_cdna2.models.inkling2_mini import dflash
from vllm_cdna2.models.inkling2_mini import dflash_cpu as cpu


def fixture():
    table = nn.Embedding(6, 4)
    norm = nn.RMSNorm(4, eps=1e-6)
    with torch.no_grad():
        norm.weight.copy_(torch.tensor([0.1, 0.5, 1.0, 2.0]))
    target = NS(
        model=NS(embed_tokens=table, embed_norm=norm, aux_hidden_state_layers=dflash.CAPTURE),
        lm_head=nn.Linear(4, 6),
        text_config=NS(num_layer_visits=48, vocab_size=dflash.VOCAB, padded_vocab_size=dflash.PADDED),
    )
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
    draft = NS(
        model=NS(embed_tokens=table, has_separate_mask_embedding=False),
        config=NS(vocab_size=dflash.PADDED, dflash_config=conf),
        lm_head=target.lm_head,
        candidate_logits_processor=NS(org_vocab_size=dflash.PADDED, soft_cap=30.0),
    )
    return target, draft


def test_live_norm_and_head_without_mutating_target():
    target, draft = fixture()
    table = target.model.embed_tokens
    dflash.bind_draft(target, draft)
    ids = torch.tensor([1, 4, 4, 4])
    assert draft.model.embed_tokens[1] is target.model.embed_norm
    assert target.model.embed_tokens is table
    assert torch.equal(draft.model.embed_tokens(ids), target.model.embed_norm(table(ids)))
    assert not torch.equal(draft.model.embed_tokens(ids), table(ids))
    assert draft.candidate_logits_processor.org_vocab_size == 200058
    assert draft.candidate_logits_processor.soft_cap is None
    with pytest.raises(ValueError):
        dflash.bind_draft(target, draft)


@pytest.mark.parametrize("invalid", ["table", "head", "mask", "capture"])
def test_no_silent_draft_fallback(invalid):
    target, draft = fixture()
    if invalid == "table":
        draft.model.embed_tokens = nn.Embedding(6, 4)
    elif invalid == "head":
        draft.lm_head = nn.Linear(4, 6)
    elif invalid == "mask":
        draft.model.has_separate_mask_embedding = True
    else:
        target.model.aux_hidden_state_layers = dflash.VISITS
    with pytest.raises(ValueError):
        dflash.bind_draft(target, draft)


@pytest.mark.parametrize("nv", [False, True])
def test_cpu_routes_match_explicit_decoding(nv):
    rng = torch.Generator().manual_seed(245)
    ids = torch.tensor([2, 0, 1, 2])
    values = torch.randn(4, 32, generator=rng).bfloat16()
    maximum = torch.tensor([[3.0], [5.0]]) if nv else None
    raw = torch.randint(0, 256 if nv else 127, (3, 4, 16 if nv else 32), generator=rng, dtype=torch.uint8)
    scales = torch.randint(
        30 if nv else 124, 64 if nv else 130, (3, 4, 2 if nv else 1), generator=rng, dtype=torch.uint8
    )
    tensors = dict(
        w=raw,
        w_scale=scales,
        w_amax=torch.tensor([1.0, 2.0, 3.0]),
        w_outer_scale_denominator=torch.tensor(2.0),
    )
    actual = cpu.CPUProjection()(tensors, "w", ids, values, maximum, 2)
    if nv:
        code = torch.tensor([reference.e2m1(i) for i in range(16)])
        packed = torch.stack([raw & 15, raw >> 4], -1).flatten(-2)
        weights = (
            code[packed.long()] * scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, -1)
        ).half()
    else:
        weights = torch.ldexp(raw.view(torch.float8_e4m3fn).float(), scales.int() - 127).bfloat16()
    expected = torch.bmm(weights[ids].float(), values.float().unsqueeze(2)).squeeze(2)
    if nv:
        expected *= maximum.repeat_interleave(2, 0) * tensors["w_amax"][ids, None] / (1536 * 2.0)
    assert torch.equal(actual, expected.bfloat16())


def test_selector_walk_uses_previous_choice():
    weights = {
        "candidate_selector.hidden_projection.weight": torch.ones(1, 1),
        "candidate_selector.predecessor_codebook": torch.tensor([[1.0], [-1.0], [1.0]]),
        "candidate_selector.successor_codebook": torch.tensor([[-1.0], [1.0], [0.0]]),
    }
    assert cpu.walk(weights, torch.ones(3, 1), 2, torch.tensor([[0, 1]] * 3), torch.zeros(3, 2)) == [1, 0, 1]
    scores = torch.tensor([60.0, 0.0, -60.0])
    assert torch.allclose(dflash.cap_edges(scores), torch.tensor([28.920826, 0.0, -28.920826]))


def test_selector_keeps_dot_precision_until_unary_add():
    pred = torch.ones(16, 256, dtype=torch.bfloat16)
    succ = torch.zeros_like(pred)
    succ[0, :2] = torch.tensor([1.0, 1 / 256])
    weights = {
        "candidate_selector.hidden_projection.weight": torch.ones(256, 1, dtype=torch.bfloat16),
        "candidate_selector.predecessor_codebook": pred,
        "candidate_selector.successor_codebook": succ,
    }
    unary = torch.zeros(7, 16)
    unary[:, 1] = 1 + 1 / 512
    hidden = torch.ones(7, 1, dtype=torch.bfloat16)
    assert cpu.walk(weights, hidden, 3, torch.arange(16).repeat(7, 1), unary) == [0] * 7


def test_convolution_does_not_wrap():
    x = torch.arange(8).float()[:, None].expand(-1, 32)
    kernel = torch.ones(2, 32)
    delta = torch.zeros(8, 2, 2)
    delta[:, 1, 1] = 1
    y = cpu.convolve(x, kernel, delta)
    assert y[:, 0].tolist() == [0, 1, 3, 5, 7, 9, 11, 13]
    assert y[:, 16].tolist() == [0, 1, 4, 7, 10, 13, 16, 19]


@pytest.mark.parametrize("accepted", range(8))
def test_rejected_rows_never_reach_the_next_block(monkeypatch, accepted):
    def features(target, ids):
        return ids[:, None], torch.arange(1, 1 + len(ids))

    def propose(weights, target, context, anchor):
        assert context[:, 0].tolist() == list(range(anchor))
        draft = list(range(anchor + 1, anchor + 8))
        if accepted < 7:
            draft[accepted] = 999
        return draft

    monkeypatch.setattr(cpu, "target_features", features)
    monkeypatch.setattr(cpu, "propose", propose)
    report = cpu.decode(None, None, [0], 2)
    assert report["accepted"] == 2 * accepted
    assert report["parity"] and report["generated"] == list(range(1, 4 + 2 * accepted))
