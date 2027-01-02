"""Small CPU guards for the Flash layout and numerical probes."""

import pytest
import torch

from vllm_cdna2.models.mistral5 import mistral5 as fixtures
from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5_flash import offline, study, tp8


def test_cutoff_order_and_tie_breaks():
    keys = torch.tensor([4.0, 3.0, 3.0, 1.0])
    ids = torch.tensor([0, 1])
    swap = study.margins(keys, ids, torch.tensor([3.0, 4.0, 3.0, 1.0]))
    assert swap == dict(internal=1.0, cutoff=0.0, order_changed=True, set_changed=False)
    assert study.margins(keys, ids, torch.tensor([4.0, 2.0, 3.0, 1.0]))["set_changed"]
    with pytest.raises(ValueError, match="ranking"):
        study.margins(keys, torch.tensor([0, 2]), keys)
    with pytest.raises(ValueError, match="keys"):
        study.margins(keys, ids, keys * torch.nan)


def test_precision_probes_restore_control_after_an_error():
    probe = study.Probe({})
    x = torch.linspace(-10, 10, 64).bfloat16()
    rms, step, activate = cpu.rms, cpu.gdp_step, cpu.activate
    ref = rms(x, x, 1e-5)
    with pytest.raises(ValueError, match="Bad result"), probe.observe():
        assert torch.equal(cpu.rms(x, x, 1e-5), ref)
        assert torch.equal(cpu.activate(x, 16, routed=True), activate(x, 16, routed=True))
        probe.compare("result", x, x * torch.nan)
    assert (cpu.rms, cpu.gdp_step, cpu.activate) == (rms, step, activate)
    assert probe.metrics["rms"]["total"] == 64


@pytest.mark.parametrize(
    "name,axis",
    [
        ("output.weight", 0),
        ("tok_embeddings.weight", 0),
        ("layers.5.experts.2.w1.weight", 0),
        ("mtp_layers.0.experts.3.w2.weight", 1),
        ("experts.3.w2.weight_scale", 1),
        ("layers.5.shared_experts.w1.weight", 0),
        ("ffn.ffn.w2.weight", 1),
    ],
)
def test_shards_are_contiguous_and_lossless(name, axis):
    w = torch.arange(16 * 128).reshape(16, 128).byte()
    parts = [tp8.shard(name, w, i) for i in range(8)]
    assert all(part.is_contiguous() for part in parts)
    assert torch.equal(torch.cat(parts, dim=axis), w)
    assert tp8.shard("gate.weight", w, 3) is w


def test_reject_broken_shards_and_reductions():
    with pytest.raises(ValueError, match="packed"):
        tp8.axis("layers.5.experts.0.w2.weight", (16, 64))
    with pytest.raises(ValueError, match="Uneven"):
        tp8.axis("output.weight", (31, 8))
    with pytest.raises(ValueError, match="projection"):
        tp8.axis("shared_experts.w3.weight", (32, 32))
    for rank in (-1, True, 8):
        with pytest.raises(ValueError, match="rank"):
            tp8.shard("gate.weight", torch.empty(1), rank)
    for parts in ([torch.zeros(2)] * 7, [torch.ones(1).bfloat16()] * 8):
        with pytest.raises(ValueError, match="eight"):
            tp8.reductions(parts)


def test_eight_way_expert_and_dense_projection():
    x = torch.linspace(-1, 1, 32).reshape(1, -1).bfloat16()
    gen = torch.Generator().manual_seed(7)

    def packed(n, k):
        return torch.randint(0, 256, (n, k // 2), generator=gen, dtype=torch.uint8), torch.full(
            (n, k // 32), 122, dtype=torch.uint8
        )

    up, down = packed(256, 32), packed(32, 256)
    full, serial, tree = tp8.expert(x, 19, up, down, 16)
    assert full.shape == (1, 32) and full.abs().max() > 0
    for partial in (serial, tree):
        torch.testing.assert_close(partial, full, atol=1e-6, rtol=1e-5)
    w = torch.randn(32, 32, generator=gen).bfloat16()
    full, serial, tree = tp8.projection(x, "shared_experts.w2", w)
    for result in (full, serial, tree):
        torch.testing.assert_close(result, x.float() @ w.float().T, atol=1e-5, rtol=1e-5)
    down[1][0, 0] = 255
    with pytest.raises(ValueError, match="MXFP4"):
        tp8.projection(x.repeat(1, 8), "experts.19.w2", *down)


def test_capacity_counts_states_per_request():
    model, _ = fixtures.fixture("flash", draft=True)
    weights = fixtures.capacity(model, 8192, 8)["weights"]
    scenarios = tp8.capacity(model, 0, weights)
    for row in scenarios:
        assert row["context"] + 3 == row["allocated"]
        cost = row["cache"] + row["state"]
        for reserve, count in row["requests"].items():
            available = ((64 - int(reserve)) << 30) - weights
            assert count == max(0, available // cost)
    with pytest.raises(ValueError, match="accounting"):
        tp8.capacity(model, 0, weights + 1)


def test_offline_shapes_and_interpreter_guard(monkeypatch):
    cfg = fixtures.fixture("flash")[0]["config"]
    moe = cfg["moe"]
    width = moe["expert_hidden_dim"] // 8
    latent = moe["expert_latent_dim"]
    assert offline.EXPERTS["flash_up"] == (latent, width, moe["num_experts_per_tok"])
    assert offline.EXPERTS["flash_down"] == (width, latent, 1)
    monkeypatch.delenv("TRITON_INTERPRET", raising=False)
    with pytest.raises(RuntimeError, match="interpreter"):
        offline.interpret()


def test_replicated_and_split_draft_storage(monkeypatch):
    weights = {
        "mtp_layers.0.experts.1.w2.weight": torch.arange(128, dtype=torch.uint8).view(1, 128),
        "mtp_layers.0.experts.1.w2.weight_scale": torch.ones(1, 8, dtype=torch.uint8),
        "mtp_norm.weight": torch.ones(32, dtype=torch.bfloat16),
    }
    assert tp8.roundtrip(weights) == dict(tensors=3, payload=200, rank_bytes=81)
    shard = tp8.shard
    monkeypatch.setattr(tp8, "shard", lambda k, t, r: shard(k, t, 7 - r))
    with pytest.raises(ValueError, match="reconstruction"):
        tp8.roundtrip(weights)


def test_refuse_missing_mxfp4_scales():
    with pytest.raises(ValueError, match="precision"):
        tp8.projection(
            torch.zeros(1, 32, dtype=torch.bfloat16), "experts.0.w1", torch.ones(32, 16, dtype=torch.uint8)
        )
