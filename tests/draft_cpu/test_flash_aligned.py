"""Numerical contracts for the opt-in Flash MI210 repair."""

import pytest
import torch

from vllm_cdna2.models.mistral5 import mistral5 as fixtures
from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5_flash import aligned, ordered


@pytest.fixture(scope="module")
def math_ops():
    return aligned.Arithmetic(torch.device("cpu"))


def config():
    return fixtures.fixture("flash", draft=True)[0]["config"]


def test_gate_bias_ranks_only_and_ties_are_stable():
    moe = config()["moe"]
    logits = torch.zeros(1, 512)
    logits[0, 37] = -1
    bias = torch.zeros(512)
    bias[37] = 3
    gains, ids = aligned.route(logits, bias, moe)
    assert ids[0].tolist() == [37, *range(9)]
    assert gains[0, 0] < gains[0, 1]
    expected, indices = cpu.route(logits, bias, moe)
    torch.testing.assert_close(gains, expected, rtol=3e-7, atol=0)
    assert torch.equal(indices, ids)
    with pytest.raises(ValueError, match="gate"):
        aligned.route(logits, bias, dict(moe, router_bias_space="score"))
    logits[0, 1] = torch.nan
    with pytest.raises(ValueError, match="gate"):
        aligned.route(logits, bias, moe)


def test_gain_normalization_has_a_fixed_order():
    from vllm_cdna2.models.mistral5_nano import ordered_sigmoid

    logits = torch.linspace(-6.0, 2.0, 512)[None]
    gains, ids = aligned.route(logits, torch.zeros(512), config()["moe"])
    s = ordered_sigmoid.sigmoid(logits).gather(1, ids)[0]
    total = s[8] + s[9]
    for term in s[:8]:
        total = total + term
    assert torch.equal(gains[0], (s.double() / total.double()).float() * 3.16)


@pytest.mark.parametrize("width", [1, 2, 3, 4, 8, 9, 10])
def test_short_attention_uses_strided_cache_and_every_row(width):
    gen = torch.Generator().manual_seed(512)
    q = torch.randn(32, 256, generator=gen).bfloat16()
    rows = torch.randn(width, 512, generator=gen).bfloat16()
    for data in (rows.float(), cpu.unpack_rows(cpu.fp8_rows(rows))):
        k, v = data.chunk(2, -1)
        out = aligned.short_attention(q, k, v)
        oracle = ((q.double() @ k.double().T / 16).softmax(-1) @ v.double()).bfloat16()
        assert out.shape == q.shape and out.dtype == q.dtype
        assert (out.float() - oracle.float()).norm() / oracle.float().norm() < 0.0005
        if width == 1:
            assert torch.equal(out, v.bfloat16().expand_as(out))


@pytest.mark.parametrize("length", [9, 10])
def test_second_attention_vector_contributes_to_denominator_and_value(length):
    q = torch.zeros(32, 256)
    k = torch.zeros(length, 256)
    v = torch.zeros_like(k)
    v[8:] = 1
    expected = torch.full_like(q, (length - 8) / length).bfloat16()
    assert torch.equal(aligned.short_attention(q, k, v), expected)


def test_short_attention_rejects_an_untested_window():
    rows = torch.zeros(11, 256)
    with pytest.raises(ValueError, match="chronological"):
        aligned.short_attention(torch.zeros(32, 256), rows, rows)


def test_rms_activations_and_weighted_sum(math_ops):
    x = torch.linspace(-32, 32, 5632).bfloat16()[None]
    for routed in (False, True):
        assert torch.equal(math_ops.activate(x, 16, routed=routed), cpu.activate(x, 16, routed=routed))
    with pytest.raises(ValueError, match="clamp"):
        math_ops.activate(x, 12, routed=True)
    with pytest.raises(ValueError, match="BF16"):
        aligned.index(x.float())
    scale = torch.ones(5632).bfloat16()
    exact = (torch.arange(5632) % 11 - 5).bfloat16()
    assert torch.equal(math_ops.rms(exact, scale, 1e-5), cpu.rms(exact, scale, 1e-5))
    slots = torch.zeros(1, 10, 1536, dtype=cpu.BF)
    slots[0, :3, 0] = torch.tensor([2**25, 1, -(2**25)], dtype=cpu.BF)
    slots[0, -1, 0] = 1
    assert math_ops.mix(slots, torch.ones(1, 10))[0, 0] == 1


def test_recurrent_tables_and_continuation(math_ops):
    gen = torch.Generator().manual_seed(42)

    def random(*shape):
        return torch.randn(*shape, generator=gen).bfloat16()

    t = {"decay.A_log": random(40), "decay.dt_bias": random(40), "o_norm.weight": random(2560)}
    widths = {"wq": 5120, "wk": 15360, "wv": 7680, "w_beta": 120, "w_decay": 40, "wo_gate": 2560}
    for key in "qkv":
        t[key + "_conv1d.weight"] = random(widths["w" + key], 4)
    t["factors"] = aligned.decay_table(t["decay.A_log"], t["decay.dt_bias"], math_ops.grid)
    x = random(1, 5632)
    ref = trial = None
    for _ in range(2):
        data = {key: random(1, width) for key, width in widths.items()}

        def project(row, _, key, data=data):
            return row if key == "wo" else data[key]

        a, states = cpu.gdp(x, t, config(), ref, project=project)
        b, actual = math_ops.gdp(x, t, config(), trial, project=project)
        ref, trial = states[0], actual[0]
        assert torch.equal(ref.conv, trial.conv)
        torch.testing.assert_close(ref.memory, trial.memory, rtol=2e-5, atol=1e-6)
        assert (a.float() - b.float()).norm() / a.float().norm() < 0.001


def test_no_implicit_device_fallback():
    with pytest.raises(ValueError, match="mode"):
        ordered.backend("other")


def test_aligned_stream_option_and_length_bound(monkeypatch, tmp_path):
    import sys

    from vllm_cdna2.models.mistral5_flash import stream

    (tmp_path / "manifest.json").write_text("{}")
    args = ["stream", "root", str(tmp_path), str(tmp_path / "out"), "--manifest", "bad", "--mode", "aligned"]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(ValueError, match="Changed Flash manifest"):
        stream.main()
    with pytest.raises(ValueError, match="ten positions"):
        stream.capture((None, None, None, {"rows": [{}] * 11}, None), None, None, pinned=True)
    with pytest.raises(ValueError, match="ten positions"):
        stream.generate((None, None, None, {"rows": [{}] * 11}, None), {}, "aligned")


@pytest.mark.parametrize("width", [1536, 7168])
def test_aligned_expert_panels_preserve_every_packed_pair_and_group(width):
    from vllm_cdna2.models.mistral5_flash import expert_panel, offline

    moe = config()["moe"]
    latent, intermediate = moe["expert_latent_dim"], moe["expert_hidden_dim"]
    assert offline.FULL["aligned_up"] == (latent, intermediate, moe["num_experts_per_tok"])
    assert offline.FULL["aligned_down"] == (intermediate, latent, 1)
    assert aligned.Aligned.expert_project is expert_panel.project
    assert ordered.Ordered.expert_project is not expert_panel.project
    x = torch.arange(width).remainder(251).bfloat16()[None]
    w = torch.arange(width // 2).byte()[None, None]
    scales = torch.arange(width // 32).byte()[None, None]
    saved = [t.clone() for t in (x, w, scales)]
    a, b, s = expert_panel.prepare(x, w, scales)
    padded = 2048 if width == 1536 else width
    assert a.shape == (1, padded) and b.shape == (1, 1, padded // 2) and s.shape == (1, 1, padded // 32)
    assert torch.equal(a[:, :width:2], x[:, 1::2])
    assert torch.equal(a[:, 1:width:2], x[:, ::2])
    assert torch.equal(b[..., : width // 2] & 15, w >> 4)
    assert torch.equal(b[..., : width // 2] >> 4, w & 15)
    assert torch.equal(s[..., : width // 32], scales)
    assert not a[:, width:].any() and not b[..., width // 2 :].any()
    assert (s[..., width // 32 :] == 127).all()
    assert all(torch.equal(t, ref) for t, ref in zip((x, w, scales), saved, strict=True))
    with pytest.raises(ValueError, match="panel"):
        expert_panel.prepare(x, w, scales[..., :-1])


def test_draft_serial_scores_and_frozen_target_are_separate():
    q = torch.zeros(32, 256, dtype=cpu.BF)
    q[:, [0, 1, 16]] = torch.tensor([2**25, 1, -(2**25)], dtype=cpu.BF)
    k = torch.ones(3, 256)
    k[1:] = 0
    v = torch.zeros_like(k)
    v[0] = 1
    assert (aligned._scores(q, k, 1)[:, 0] == 0).all()
    assert (aligned._scores(q, k, 16)[:, 0] == 1).all()
    assert (aligned.short_attention(q, k, v, width=1) == torch.tensor(1 / 3).bfloat16()).all()
    assert (aligned.short_attention(q, k, v) > torch.tensor(1 / 3).bfloat16()).all()
    with pytest.raises(ValueError, match="reduction"):
        aligned.short_attention(q, k, v, width=8)


@pytest.mark.parametrize("width", [1, 16, 8])
def test_probe_only_accepts_supported_draft_reductions(monkeypatch, width):
    rng = torch.get_rng_state()
    monkeypatch.setattr(torch.Tensor, "__matmul__", lambda q, kt: aligned._scores(q, kt.T, width))
    if width == 8:
        with pytest.raises(ValueError, match="Unrecognized"):
            aligned.draft_width()
    else:
        assert aligned.draft_width() == width
    assert torch.equal(rng, torch.get_rng_state())
