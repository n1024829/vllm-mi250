from types import SimpleNamespace as NS

import pytest
import torch
from torch import nn

from cdna2 import dspark, dspark_cpu as cpu, dspark_emulate as em
from cdna2.numerics import visits
from cdna2.models import MINI, models


@pytest.mark.parametrize("accepted", range(8))
def test_all_rejection_lengths(accepted):
    def target(ids):
        return torch.tensor(ids)[:, None], list(range(1, len(ids) + 1))

    def propose(taps, anchor):
        assert taps[:, 0].tolist() == list(range(anchor))
        result = list(range(anchor + 1, anchor + 8))
        result[accepted:] = [999] * (7 - accepted)
        return result, {}

    report = cpu.decode(target, propose, [0], 2)
    assert report["accepted"] == 2 * accepted and report["parity"]
    assert report["generated"] == list(range(1, 4 + 2 * accepted))
    assert [s["bonus"] for s in report["steps"]] == [accepted == 7] * 2


def test_first_divergence():
    def target(ids):
        scores = list(range(1, len(ids) + 1))
        if len(ids) == 2:
            scores[-1] = 66
        return torch.tensor(ids), scores

    out = cpu.decode(target, lambda *args: ([999] * 7, {}), [0], 1)
    assert not out["parity"] and out["first_divergence"] == dict(position=1, expected=66, observed=2)


def test_raw_partial_block_inputs_and_final_norm():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList(nn.Identity() for _ in range(24))

        def forward(self, input_ids, use_cache):
            for n, (i, _) in enumerate(visits(models()[MINI]["config"]["text_config"])):
                self.layers[i](torch.full((1, 2, 1), n))
            return NS(last_hidden_state=torch.full((1, 2, 1), 777))

    text = Model()
    target = NS(
        model=NS(language_model=text), lm_head=lambda x: torch.zeros(2, 200058), logit_softcap=lambda x: x
    )
    taps, _ = cpu.features(target, [8, 1])
    assert taps.squeeze(-1).tolist() == [[5, 23, 41, 777]] * 2
    assert all(not layer._forward_pre_hooks for layer in text.layers)


def test_mask_and_mixed_page_boundaries():
    # Uniform zero Q/K proves the first query sees the last mask and that
    # only the local layer excludes the oldest context position.
    q = torch.zeros(16, 2, 4)
    pages = torch.zeros(72, 1, 16, 8)
    slots = torch.tensor([0, 1024, 1032, -1, 1056, 1064])
    values = torch.tensor([1033.0, 1032.0, 1032.0, 9999.0, 9.0, 18.0])[:, None, None].expand(-1, 1, 4)
    em.write(None, torch.zeros_like(values), values, pages, slots)
    assert not pages[-1].any()
    table = torch.stack([torch.arange(66), torch.arange(66, 132) % 72])
    k, v = pages.transpose(1, 2).split(4, -1)
    y = torch.empty(16, 8)
    for window in (1032, 0):
        em.attention(
            q,
            k,
            v,
            y,
            block_table=table,
            cache_seqlens=torch.tensor([1033, 9]),
            cu_seqlens_q=torch.tensor([0, 8, 16]),
            block=8,
            window=window,
            num_splits=1,
        )
        torch.testing.assert_close(y[:8], torch.full_like(y[:8], 2 if window else 3097 / 1033))
        torch.testing.assert_close(y[8:], torch.full_like(y[8:], 3.0))


def test_softcap_after_bf16_sum_and_markov_rounding():
    a = torch.tensor([[20.0, 1.0, 2.0]], dtype=torch.bfloat16)
    b = torch.tensor([[0.0625, 2.0, 1000.0]], dtype=torch.bfloat16)
    logits = em.cap(a, b, 30.0)
    assert torch.equal(logits, (30 * torch.tanh((a + b).float() / 30)).bfloat16())
    assert logits.argmax().item() == 2 and logits[:, :2].argmax().item() == 0
    torch.manual_seed(51)
    raw = torch.randn(3, 768)
    state = torch.randn(3, 256).bfloat16()
    updated, latent = em.gate(raw, state)
    g, c, o = raw.bfloat16().chunk(3, -1)
    assert torch.equal(updated, g.sigmoid() * state + (1 - g.sigmoid()) * c.tanh())
    assert torch.equal(latent, o.tanh())
    assert not torch.equal(
        updated, (g.float().sigmoid() * state + (1 - g.float().sigmoid()) * c.float().tanh()).bfloat16()
    )


def test_small_full_meta_tensor_mapping():
    c = dspark.profile(dspark.SMALL)
    w = {k: torch.empty(shape, device="meta", dtype=torch.bfloat16) for k, shape in dspark.shapes(c).items()}
    for i in range(5):
        p = f"layers.{i}."
        qkv = torch.cat([w[p + "self_attn." + part + "_proj.weight"] for part in "qkv"])
        assert qkv.shape == (8192, 4608)
        assert torch.cat([w[p + "mlp." + k + "_proj.weight"] for k in ("gate", "up")]).shape == (36864, 4608)
    assert w["fuse_weight"].shape == (6, 8)
