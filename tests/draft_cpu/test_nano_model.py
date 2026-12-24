"""Nano regression suite for routing, TP loading and speculative GDP recovery."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5_nano import layout, model, weights


def test_precise_bf16_projection_rounding():
    x = torch.ones(1, 3072, dtype=cpu.BF)
    matrix = torch.zeros(1025, 3072, dtype=cpu.BF)
    matrix[:, 0] = 1
    matrix[:, 1] = 2**-8
    matrix[-1, 2] = 2**-21
    y = weights.precise_bf16(x, matrix)
    assert y.shape == (1, 1025) and y.dtype == cpu.BF
    assert (y[0, :-1] == 1).all() and y[0, -1] == 1 + 2**-7
    with pytest.raises(ValueError):
        weights.precise_bf16(x.repeat(2, 1), matrix)


def test_serial_projections_cover_activation_and_router():
    bank = weights.Bank("cpu", 0, 1, False)
    bank.values = {
        "test.weight": torch.ones(8, 8, dtype=cpu.BF),
        "gate.weight": torch.zeros(512, 8),
        "router_biases": torch.zeros(512),
        "routed_expert_norm.weight": torch.ones(8),
    }
    x = torch.ones(7, 8, dtype=cpu.BF)
    with patch.object(cpu, "linear", side_effect=lambda x, *_: x) as called:
        bank.linear(x, "test")
        assert called.call_count == 1
        bank.serial_projections = True
        called.reset_mock()
        result = bank.linear(x, "test", activate=True)
        assert [len(c.args[0]) for c in called.call_args_list] == [1] * 7
        assert torch.equal(result, cpu.activate(x, 16.0, routed=False))
    with (
        patch.object(bank, "linear", side_effect=lambda x, *_: x),
        patch.object(bank, "partial", side_effect=lambda x, *_: x) as calls,
    ):
        y, ids = model.routed(bank, "", x, lambda a: a)
        assert y.shape == x.shape and ids.tolist() == [list(range(10))] * 7
        assert [len(c.args[0]) for c in calls.call_args_list] == [1] * 7


def test_inventory_and_no_nvidia_imports():
    import ast
    from pathlib import Path

    for f in Path(layout.__file__).parent.glob("*.py"):
        for node in ast.walk(ast.parse(f.read_bytes())):
            if isinstance(node, ast.ImportFrom):
                assert "nvidia" not in (node.module or "")
    target, draft = [dict(layout.schema(d)) for d in (False, True)]
    assert (len(target), len(draft)) == (58504, 2081)
    assert not target.keys() & draft.keys()
    assert sum(k.endswith("qscale_weight") for k in {**target, **draft}) == 112
    assert layout.hf_config()["layers_block_type"].count("attention") == 8
    assert layout.hf_config()["layers_block_type"].count("mamba") == 32
    assert layout.hf_config(True)["num_hidden_layers"] == 1


def test_bias_selects_only_and_ties_are_stable():
    logits = torch.arange(512, dtype=torch.float32).neg().expand(2, -1)
    bias = torch.zeros(512)
    bias[11] = 2
    gains, ids = model.route(logits, bias)
    assert ids[0, 0] == 11 and gains[0, 0] < gains[0, 1]
    torch.testing.assert_close((gains, ids), cpu.route(logits, bias, layout.config()["moe"]))
    assert model.route(torch.zeros(1, 512), torch.zeros(512))[1].tolist() == [list(range(10))]


def test_packed_tp_slices_and_scales_round_trip():
    keys = {k: v for k, v in layout.schema() if k.startswith("layers.5.experts.0.")}
    raw = {k: torch.randint(255, shape, dtype=torch.uint8) for k, (_, shape, _) in keys.items()}
    ranks = [weights.stream(raw.items(), keys, "cpu", i, 2, count=1) for i in (0, 1)]
    for name, value in raw.items():
        key, _ = weights.unpack_key(name)
        axis = keys[name][2]
        assert torch.equal(value, torch.cat([r[key][0] for r in ranks], axis))
    k = "layers.5.experts.0.w2.weight_scale"
    raw[k][0, 0] = 255
    with pytest.raises(ValueError, match="Reserved"):
        weights.stream(raw.items(), keys, "cpu", count=1)
    raw[k] = raw[k][:, :-1]
    with pytest.raises(ValueError, match="Wrong shape"):
        weights.stream(raw.items(), keys, "cpu", count=1)


def test_loader_orders_duplicates_and_non_finite():
    specs = {"a.weight": ("BF16", (8, 64), None), "a.qscale_weight": ("F32", (8, 2), None)}
    w = ("a.weight", torch.ones(8, 64, dtype=cpu.BF))
    s = ("a.qscale_weight", torch.ones(8, 2))
    a, b = (weights.stream(order, specs, "cpu")["a.weight"] for order in ([s, w], [w, s]))
    assert torch.equal(a.raw, b.raw) and torch.equal(a.codes, b.codes)
    for invalid in ([s], [w], [w, s, s], [w, w, s], [w, s, ("bad", w[1])], [(w[0], w[1].float()), s]):
        with pytest.raises(ValueError):
            weights.stream(invalid, specs, "cpu")
    s[1][0, 0] = 1.25
    with pytest.raises(ValueError):
        weights.stream([s, w], specs, "cpu")


def test_draft_shortcut_is_pre_attention():
    w = weights.Bank("cpu", 0, 1, True)
    p = "mtp_layers.0."
    for key in [
        "mtp_norm",
        "mtp_norm_e",
        "mtp_norm_h",
        p + "shortcut_moe_pre_norm",
        p + "attention_norm",
        p + "ffn_norm",
    ]:
        w.values[key + ".weight"] = torch.ones(4, dtype=cpu.BF)
    w.values["mtp_linear.weight"] = torch.eye(4, 8, dtype=cpu.BF)
    x = torch.tensor([[1, 2, 3, 4]], dtype=cpu.BF)
    saved = cpu.rms(cpu.rms(x, w["mtp_norm_e.weight"]), w[p + "shortcut_moe_pre_norm.weight"])
    with (
        patch.object(model, "attention", return_value=x.flip(1)),
        patch.object(model, "ffn", return_value=x),
        patch.object(model, "routed", return_value=(x, None)) as expert,
    ):
        model.draft_step(w, x, x, None, None, None)
    torch.testing.assert_close(saved, expert.call_args.args[2], atol=0, rtol=0)


@pytest.mark.parametrize("accepted", [1, 2, 3, 4])
@pytest.mark.parametrize("reuse", [False, True])
def test_padded_gdp_uses_last_accepted_snapshot(accepted, reuse):
    from functools import cache

    # Isolate scheduler addressing from projection arithmetic, which is
    # checked separately with all four snapshots of the real layer.
    backing = torch.arange(16.0).view(16, 1, 1).expand(-1, 6, 1).clone()
    memory = torch.arange(16.0).view(16, 1).clone()
    conv = backing[::2]
    conv[1, :, 0] = torch.arange(6.0)
    original = backing.clone()
    states = memory[::2]
    ids = [1, 4, 3, 2]
    meta = SimpleNamespace(
        non_spec_state_indices_tensor=None,
        spec_state_indices_tensor=torch.tensor([ids, [0] * 4, [-1] * 4]),
        spec_query_start_loc=torch.tensor([0, 3, 4, 4]),
        spec_token_indx=torch.tensor([1, 2, 0, 3]),
        num_accepted_tokens=torch.tensor([accepted, 1, 1]),
    )

    def window(w, p, x, history, state):
        assert history[:, 0].tolist() == list(range(accepted - 1, accepted + 2))
        assert state.item() == 2 * ids[accepted - 1]
        return x + 1, torch.cat((history, x))[1:], x + 10

    x = torch.arange(4.0).view(-1, 1)
    with patch.object(model, "gdp_window", window):
        result = model.gdp(None, "", x, (conv, states), meta, cache(torch.Tensor.tolist) if reuse else None)
    assert result[:, 0].tolist() == [1, 2, 3, 0]
    assert states[ids, 0].tolist() == [11, 12, 10, 4]
    assert torch.equal(backing[1::2], original[1::2])
    assert torch.equal(backing[0], original[0])
    assert torch.equal(memory[1::2, 0], torch.arange(1.0, 16.0, 2))


def test_mtp_metadata_reuse_is_local_to_one_forward(monkeypatch):
    slots = torch.tensor([1, 2])
    other = torch.tensor([3, 4])
    values = []

    def step(w, p, kind, moe, streams, pool, meta, reduce, host_rows):
        values.append(host_rows(meta))
        return streams

    monkeypatch.setattr(model, "block", step)
    monkeypatch.setattr(model, "layers", lambda: [(i, "M", False) for i in range(3)])
    monkeypatch.setattr(model, "config", lambda: {"norm_eps": 1e-5})

    class TestBank(SimpleNamespace):
        def __getitem__(self, _key):
            return None

    w = TestBank(
        cache_mtp_metadata=True, mtp_metadata_hits=0, ordered=SimpleNamespace(wide_read=lambda x, *_: x)
    )
    for pos in (1, 5):
        slots[0] = pos
        model.target(w, torch.ones((1, 1)), lambda i: (None, other if i == 2 else slots), None)
    assert w.mtp_metadata_hits == 2
    assert values == [[1, 2], [1, 2], [3, 4], [5, 2], [5, 2], [3, 4]]
