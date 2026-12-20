import pytest
import torch

from vllm_cdna2.kernels.common.nvfp4 import packed
from vllm_cdna2.kernels.common.reference import packed_cpu
from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5 import mistral5_fast as fast


def test_every_packed_byte_and_legal_scale_gives_identical_bf16_pairs():
    p = packed.Projection("mxfp4", 1, 255, 512, 1)
    raw = torch.arange(256, dtype=torch.uint8).repeat(255, 1)
    scales = torch.arange(255, dtype=torch.uint8)[:, None].repeat(1, 16)
    control = packed_cpu.decode(p, raw, scales)
    assert torch.equal(fast._decode_pairs(raw, scales).view(torch.int16), control.view(torch.int16))


def test_every_eligible_mini_mxfp8_pair_and_signed_zeros():
    byte = torch.arange(256, dtype=torch.uint8)
    byte[(byte & 127) == 127] = 0
    codes = torch.arange(10, 247, dtype=torch.int32)[:, None].expand(-1, 8).contiguous()
    scales = (codes << 23).view(torch.float32)
    w = (byte.view(cpu.FP8).float()[None] * scales.repeat_interleave(32, -1)).to(cpu.BF)
    bank = fast.MXLinear.pack(w, scales)
    assert bank.variant == "trunc_signed"
    assert torch.equal(bank.codes, codes.byte())
    assert torch.equal(bank.raw, byte.expand_as(w))
    assert torch.equal(torch.cat(list(bank.tiles())).view(torch.int32), w.float().view(torch.int32))


@pytest.mark.parametrize("code", [1, 9, 10, 246, 247, 254])
def test_only_complete_eligible_matrices_take_the_shortcut(code):
    scale = torch.ones(257, 2)
    scale[-1, -1] = 2.0 ** (code - 127)
    w = torch.ones(257, 64, dtype=cpu.BF)
    w[-1, -32:] = scale[-1, -1]
    bank = fast.MXLinear.pack(w, scale)
    assert bank.variant == ("trunc_signed" if 10 <= code <= 246 else "lookup")
    assert torch.equal(torch.cat(list(bank.tiles())), w.float())
    for bad in [float("nan"), -float("inf")]:
        w[-1, -1] = bad
        with pytest.raises(ValueError):
            fast.MXLinear.pack(w, scale)


def test_preparation_drops_sidecars_and_never_requantizes_weights(monkeypatch):
    rng = torch.Generator().manual_seed(3)
    w = torch.randn(512, 128, generator=rng).bfloat16()
    x = torch.randn(4, 128, generator=rng).bfloat16()
    t = {"w.weight": w, "w.qscale_weight": torch.full((512, 4), 2.0**-6), "v.weight": w}
    expected = [cpu.linear(x, t, k) for k in ("w", "v")]
    ready = fast.prepare(t)
    assert list(ready) == ["w.weight", "v.weight"]
    assert isinstance(ready["v.weight"], fast.BFLinear)
    assert ready["w.weight"].raw.numel() == w.numel()
    monkeypatch.setattr(cpu, "mx_weight", lambda *a: pytest.fail("repacked after preparation"))
    for _ in range(2):
        for key, control in zip(("w", "v"), expected):
            assert torch.equal(cpu.linear(x, ready, key), control)


@pytest.mark.parametrize("routed", [False, True])
def test_mini_table_uses_mistral_clamp_and_rounding(routed):
    t = fast.activation_table(routed=routed)
    x = torch.arange(65536).short().view(cpu.BF)
    y = 16 * torch.tanh(x.float() / 16)
    expected = (y.bfloat16() if routed else y).relu().square().bfloat16()
    torch.testing.assert_close(t, expected, equal_nan=True, atol=0.0, rtol=0.0)


def test_direct_experts_and_repeated_routes_skip_padding_and_keep_slot_order():
    rng = torch.Generator().manual_seed(5)
    experts = [17, 511, 10]
    t = {}
    for e in experts:
        for p, n, k in ((1, 128, 64), (2, 64, 128)):
            key = f"experts.{e}.w{p}."
            t[key + "weight"] = torch.randint(256, (n, k // 2), dtype=torch.uint8, generator=rng)
            t[key + "weight_scale"] = torch.randint(116, 124, (n, k // 32), dtype=torch.uint8, generator=rng)
            t[key + "weight_scale"][0, 0] = 0
    banks = [cpu.bank(t, experts, p) for p in (1, 2)]
    ids = torch.tensor([[511, 17], [17, 511], [-1, 10], [-1, -1]])
    x = torch.randn(4, 64, generator=rng).bfloat16()
    for width in fast.WIDTHS:
        control = cpu.expert_slots(x[:width], ids[:width], experts, *banks, 16.0)
        assert torch.equal(fast.routed_slots(x[:width], ids[:width], t, 16.0), control)
    with pytest.raises(ValueError, match="Missing"):
        fast.routed_slots(x[:1], torch.tensor([[0]]), t, 16.0)
    t["experts.17.w2.weight_scale"][1, 1] = 255
    with pytest.raises(ValueError, match="MXFP4"):
        fast.routed_slots(x, ids, t, 16.0)


def test_overlap_join_and_worker_errors(monkeypatch):
    import threading

    entered = threading.Event()
    done = threading.Event()

    def worker(*args):
        entered.set()
        assert done.wait(10)
        return "routed"

    def shared():
        assert entered.wait(10)
        done.set()
        return "shared"

    monkeypatch.setattr(fast, "routed", worker)
    assert fast.branches(None, None, None, None, None, shared) == ("shared", "routed")

    def fail(*args):
        raise ValueError("worker failure")

    monkeypatch.setattr(fast, "routed", fail)
    with pytest.raises(ValueError, match="worker failure"):
        fast.branches(None, None, None, None, None, shared)


@pytest.mark.parametrize("heads", [4, 8])
def test_tiled_sparse_index_retains_causal_ties_and_padding(heads):
    gen = torch.Generator().manual_seed(10)
    q = torch.randn(heads, 128, generator=gen).bfloat16()
    keys = torch.randn(6191, 128, generator=gen).bfloat16()
    index = cpu.fp8_rows(keys)
    for weights in (torch.zeros(heads), torch.randn(heads, generator=gen).bfloat16()):
        for end in (1, 17, 2048, 6145, len(keys)):
            expected = cpu.sparse_indices(q, weights, index, 2048, end)
            assert torch.equal(fast.sparse_indices(q, weights, index, 2048, end), expected)
    with pytest.raises(ValueError):
        fast.sparse_indices(q, weights, index, 2048, 0)


def test_verifier_reuses_storage_and_restores_only_live_prefixes():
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
    rng = torch.Generator().manual_seed(6)
    t = {
        key + ".weight": torch.randn(n, d, generator=rng).bfloat16()
        for key, n, d in (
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
    x = torch.randn(5, 8, generator=rng).bfloat16()
    y, states = cpu.gdp(x, t, cfg)
    ws = fast.Verifier(cfg)
    ptrs = [a.data_ptr() for a in (ws.history, ws.memory, ws.output)]
    assert torch.equal(ws.verify(x[:4], t), y[:4])
    for accepted in (3, 2, 1, 0):
        snap = ws.accept(accepted)
        assert torch.equal(snap.conv, states[accepted].conv)
        assert torch.equal(snap.memory, states[accepted].memory)
    for width in (2, 4, 1):
        assert torch.equal(ws.verify(x[1 : width + 1], t, snap), y[1 : width + 1])
        assert torch.equal(ws.accept(width - 1).memory, states[width].memory)
        assert torch.equal(snap.conv, states[0].conv)
        with pytest.raises(ValueError):
            ws.accept(width)
        assert [a.data_ptr() for a in (ws.history, ws.memory, ws.output)] == ptrs
    with pytest.raises(ValueError):
        ws.verify(x[:3], t)
    with pytest.raises(ValueError):
        ws.accept(0)
