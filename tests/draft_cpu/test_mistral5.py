import math

import pytest
import torch

from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5 import mistral5_draft as draft
from vllm_cdna2.models.mistral5.mistral5_probe import controls, dense_slots


@pytest.mark.parametrize("mode,first", [("score", 1), ("logit", 0)])
def test_select_by_bias_but_weight_unbiased_and_clear_padding(mode, first):
    moe = dict(router_bias_space=mode, num_experts=4, num_experts_per_tok=2, routed_scale=3.16)
    logits = torch.tensor([[2.0, 1.0, -1.0, -2.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    bias = torch.tensor([0.0, 0.5, 0.0, 0.0])
    weights, ids = cpu.route(logits, bias, moe, torch.tensor([False, False, True]))
    assert ids.tolist() == [[first, 1 - first], [1, 0], [-1, -1]]
    assert weights[0, first].item() == pytest.approx(3.16 / (1 + (1 + math.exp(-2)) / (1 + math.exp(-1))))
    torch.testing.assert_close(weights.sum(-1), torch.tensor([3.16, 3.16, 0.0]))
    with pytest.raises(ValueError):
        cpu.route(logits, bias, {**moe, "router_bias_space": "unknown"})
    with pytest.raises(ValueError):
        cpu.route(logits * float("nan"), bias, moe)


def test_clamp_rounding_and_fp8_boundaries():
    x = torch.linspace(-128.0, 128.0, 4096).bfloat16()
    y = 16 * torch.tanh(x.float() / 16)
    a = cpu.activate(x, 16, routed=True)
    b = cpu.activate(x, 16, routed=False)
    assert torch.equal(a, y.bfloat16().clamp_min(0).square())
    assert torch.equal(b, y.clamp_min(0).square().bfloat16()) and not torch.equal(a, b)
    assert a[0] == 0 and a[-1] == 256
    z = torch.zeros(4, 32)
    z[:, 0] = torch.tensor([0.0, 448.0, 450.0, -224.0])
    q, s = cpu.fp8_groups(z)
    assert s.flatten().tolist() == [0.0, 1.0, 2.0, 0.5]
    assert q.float()[:, 0].tolist() == [0.0, 448.0, 224.0, -448.0]
    assert cpu.mx_input(z)[:, 0].tolist() == [0.0, 448.0, 448.0, -224.0]
    w, e = cpu.mx_weight(z, torch.ones_like(s))
    assert w.float()[2, 0] == 448 and (e == 127).all()
    for bad in (0, 0.75, -1, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            cpu.mx_weight(z, torch.full_like(s, bad))


def test_routing_compaction_and_exact_dyadic_oracle():
    # Both active rows address the same sparse global bank in opposite orders.
    ids = torch.tensor([[511, 0], [0, 511], [-1, -1]], dtype=torch.int32)
    w = torch.tensor([0x21, 0x42], dtype=torch.uint8)[:, None, None].expand(2, 32, 16).contiguous()
    scales = torch.full((2, 32, 1), 124, dtype=torch.uint8)
    x = torch.ones(3, 32, dtype=cpu.BF)
    bank = w, scales
    y = cpu.expert_slots(x, ids, [0, 511], bank, bank, 16.0)
    control = dense_slots(x[:1], bank, bank, 16.0, None)
    assert torch.equal(y[0].flip(0), control[0]) and torch.equal(y[1], control[0])
    assert not y[2].any() and not torch.equal(y[0, 0], y[0, 1])
    with pytest.raises(ValueError, match="Missing"):
        cpu.expert_slots(x, ids, [0, 1], bank, bank, 16.0)
    with pytest.raises(ValueError, match="Invalid MXFP4"):
        cpu.bank({"experts.1.w1.weight": w[0], "experts.1.w1.weight_scale": scales[0] + 131}, [1], 1)


def test_wide_streams_keep_the_shortcut_input_separate():
    x = torch.tensor([[[1.0, 2.0], [3.0, -2.0], [-1.0, 1.0]]], dtype=cpu.BF)
    zero = torch.zeros(3)
    shortcut = cpu.wide_read(x, zero, torch.ones(2), 1e-5)
    expected = torch.tensor([[1.5, 0.5]]) / math.sqrt(1.25 + 1e-5)
    assert torch.equal(shortcut, expected.bfloat16())
    t = {"ffn.writer.write_logit": zero, "ffn.writer.discount.retention_logit": zero}
    updated = cpu.wide_write(x, torch.tensor([[0.25, -0.125]]), t, "ffn", 0.1)
    assert torch.equal(updated, (0.95 * x.float() + torch.tensor([0.25, -0.125])).bfloat16())
    assert not torch.equal(cpu.wide_read(updated, zero, torch.ones(2), 1e-5), shortcut)
    assert torch.equal(cpu.wide_read(x, zero, torch.ones(2), 1e-5), shortcut)


def test_cache_encoding_and_causal_selection():
    values = torch.zeros(4, 512)
    values[:, :256] = torch.arange(4.0)[:, None]
    values[:, 256:] = (torch.arange(4.0) * 2)[:, None]
    rows = cpu.fp8_rows(values)
    assert rows.shape == (4, 528)
    assert torch.equal(cpu.unpack_rows(rows), values)
    assert rows[1, 512:].view(torch.float32).tolist() == [1 / 256, 1 / 256, 1 / 128, 1 / 128]
    index = cpu.fp8_rows(values[:, :128])
    assert index.shape == (4, 132)
    iq = torch.stack([torch.ones(128), -torch.ones(128)])
    ids = cpu.sparse_indices(iq, torch.tensor([1.0, 2.0]), index, 4, end=3)
    assert ids.tolist() == [2, 1, 0, -1]
    assert cpu.sparse_indices(iq, torch.tensor([1.0, 2.0]), index, 1, end=3).tolist() == [2]
    q = torch.zeros(2, 256)
    assert torch.equal(cpu.sparse_mqa(q, rows, ids, end=3), torch.full_like(q, 2.0))
    for bad in ([2, 3], [1, 1], [-1, -1], [-2, 1]):
        with pytest.raises(ValueError):
            cpu.sparse_mqa(q, rows, torch.tensor(bad), end=3)


def test_three_delta_updates_match_independent_affine_composition():
    # Independent double-precision composition in [key,value] orientation.
    gen = torch.Generator().manual_seed(1)
    state = torch.randn(2, 4, 8, generator=gen)
    q = torch.randn(2, 8, generator=gen)
    k = torch.randn(2, 3, 8, generator=gen)
    v = torch.randn(2, 3, 4, generator=gen)
    beta = torch.rand(2, 3, generator=gen)
    decay = torch.tensor([-0.1, -1.0])
    y, updated = cpu.gdp_step(state, q, k, v, beta, decay)
    for head in range(2):
        s = state[head].double().T * math.exp(decay[head])
        for j in range(3):
            key = k[head, j].double()
            key /= key.norm()
            rate = beta[head, j].item()
            s = (torch.eye(8) - rate * torch.outer(key, key)) @ s + rate * torch.outer(
                key, v[head, j].double()
            )
        torch.testing.assert_close(updated[head].double(), s.T, atol=5e-7, rtol=1e-6)
        query = q[head].double()
        assert torch.equal(y[head], (query @ s / (query.norm() * math.sqrt(8))).bfloat16())
    args = torch.zeros(2), torch.full((2,), 40.0), torch.zeros(2)
    assert cpu.decay_logits(*args, -20).tolist() == [-20.0, -20.0]
    assert cpu.decay_logits(*args, None).tolist() == [-40.0, -40.0]


def test_conv_and_recurrent_rollback_no_alias():
    g = torch.Generator().manual_seed(12)
    cfg = dict(
        norm_eps=1e-5,
        gdp=dict(
            n_qk_heads=2,
            n_v_heads=2,
            qk_head_dim=8,
            v_head_dim=4,
            num_householder=3,
            conv_kernel_size=4,
            decay=dict(lower_bound=-20),
        ),
    )
    t = {
        k + ".weight": torch.randn(n, d, generator=g).bfloat16()
        for k, n, d in (
            ("wq", 16, 8),
            ("wk", 48, 8),
            ("wv", 24, 8),
            ("w_decay", 2, 8),
            ("w_beta", 6, 8),
            ("wo_gate", 8, 8),
            ("wo", 8, 8),
            ("q_conv1d", 16, 4),
            ("k_conv1d", 48, 4),
            ("v_conv1d", 24, 4),
        )
    }
    t.update({"decay.A_log": torch.zeros(2), "decay.dt_bias": torch.zeros(2), "o_norm.weight": torch.ones(8)})
    x = torch.randn(5, 8, generator=g).bfloat16()
    y, states = cpu.gdp(x, t, cfg)
    assert states[0].conv.shape == (3, 88) and states[0].memory.shape == (2, 4, 8)
    for n in range(1, 5):
        resumed, cache = cpu.gdp(x[n:], t, cfg, states[n - 1])
        assert torch.equal(resumed, y[n:])
        assert torch.equal(cache[-1].conv, states[-1].conv)
        assert torch.equal(cache[-1].memory, states[-1].memory)
        assert cache[-1].memory.data_ptr() != states[-1].memory.data_ptr()


def test_modified_reference_rejected_before_execution(tmp_path):
    (tmp_path / "moe.py").write_text("raise AssertionError")
    with pytest.raises(ValueError, match="pinned"):
        controls(tmp_path)


@pytest.mark.parametrize("shortcut", [True, False])
def test_restricted_draft_feedback_and_causal_kv(shortcut):
    cfg = dict(
        dim=32,
        norm_eps=1e-5,
        n_heads=1,
        head_dim=32,
        squared_relu_tanh_clamp_scale=16.0,
        moe=dict(num_experts=2, num_experts_per_tok=2, routed_scale=3.16, router_bias_space="score"),
        mtp=dict(shortcut_moe=shortcut, dsa=dict(topk=3, fp8_kv_cache=False)),
    )
    gen = torch.Generator().manual_seed(32)
    eye = torch.eye(32, dtype=cpu.BF)
    t = {
        k + ".weight": eye
        for k in (
            "attention.wq",
            "attention.wk",
            "attention.wv",
            "attention.wo",
            "routed_expert_down_proj",
            "routed_expert_up_proj",
            "shared_experts.w1",
            "shared_experts.w2",
        )
    }
    t.update({"gate.weight": eye[:2], "router_biases": torch.zeros(2)})
    for key in ("attention_norm", "ffn_norm", "routed_expert_norm"):
        t[key + ".weight"] = torch.ones(32)
    if shortcut:
        t["shortcut_moe_pre_norm.weight"] = torch.ones(32)
    for i in (0, 1):
        for part in ("w1", "w2"):
            key = f"experts.{i}.{part}."
            t[key + "weight"] = torch.full((32, 16), 0x11, dtype=torch.uint8)
            t[key + "weight_scale"] = torch.full((32, 1), 120, dtype=torch.uint8)
    w = {"mtp_layers.0." + key: value for key, value in t.items()}
    for key in ("mtp_norm", "mtp_norm_e", "mtp_norm_h"):
        w[key + ".weight"] = torch.ones(32)
    w["mtp_linear.weight"] = torch.cat((eye, -eye), dim=1)
    for key in ("tok_embeddings", "output"):
        w[key + ".weight"] = torch.randn(1024, 32, generator=gen).bfloat16()
    state = draft.inputs(cfg)
    for i in range(3):
        step = draft.prepare(*state, w, cfg)
        token, hidden, cache = draft.finish(step, w, cfg)
        assert cache.shape == (i + 1, 64)
        if i:
            assert torch.equal(cache[:-1], state[2])
        if shortcut:
            emb = cpu.rms(w["tok_embeddings.weight"][state[0] : state[0] + 1], torch.ones(32))
            expected = cpu.rms(emb - cpu.rms(state[1], torch.ones(32)), torch.ones(32))
            assert torch.equal(step[3], expected)
        else:
            assert torch.equal(step[3], step[2])
        assert token == int((w["output.weight"].float() @ hidden[0].float()).argmax())
        state = token, hidden, cache
    with pytest.raises(ValueError, match="short"):
        draft.prepare(*state, w, cfg)
