"""Exercise comparison hooks with CPU tensors and deterministic substitutes for device launches."""

import sys
from types import SimpleNamespace

import pytest
import torch

from vllm_cdna2.models.inkling2_mini.probe_detail import install


@pytest.mark.parametrize("page", (16, 64))
def test_hook_rows_across_page_boundary(monkeypatch, tmp_path, page):
    record = {}
    state = {"layer": 0}

    def observe(name, value, *, detail):
        assert detail and value.ndim == 2
        record[name] = value.clone()

    def launch(q, k, v, rel, out, lse):
        if out is None:
            return torch.tensor([1.0, 3.0]).view(2, 1, 1), torch.tensor([[0.0, 1.0]])
        return out, lse

    ops = SimpleNamespace(_launch=launch)

    def kernel(q, k, v, rel, gate, sinks, output, **kw):
        ops._launch(q, k, v, rel, None, None)
        output.fill_(4.0)

    attn = SimpleNamespace(rel_decode_attention=kernel, gated_rel_attention=kernel)
    conv = SimpleNamespace(short_conv=lambda x, *args: x)
    monkeypatch.setitem(
        sys.modules, "vllm_cdna2.models.inkling2.backend", SimpleNamespace(attention=attn, sconv=conv)
    )
    monkeypatch.setitem(sys.modules, "vllm_cdna2.kernels.common.attention", SimpleNamespace(attention=ops))
    install(state, observe, tmp_path)
    # Absolute position 128 is the first token of a new page in both configurations.
    table = torch.arange(256 // page).flip(0).view(1, -1)
    positions = torch.tensor([128])
    state["positions"] = positions
    cache = torch.arange(256).reshape(-1, page, 1, 1).bfloat16()
    q = torch.zeros(1, 1, 1)
    x = q.flatten(1)
    attn.rel_decode_attention(
        q, cache, cache, torch.arange(1280).reshape(1, 1, -1), x, x, x.clone(), block_table=table
    )
    assert record["relative_bias"][0, 128] == 1152
    assert record["key"][0, 128] == cache[table[0, 128 // page], 0, 0, 0]
    assert not record["key"][0, 129:].any()
    assert record["reconstructed_attention"].item() == pytest.approx(7 / 3)
    assert record["gated_output"].item() == 4.0
    state.update(layer=5)
    taps = torch.tensor([[0.25, 0.5, 1.0]])
    seq = torch.tensor([0])
    slots = torch.tensor([1])
    data = torch.tensor([[3.0]], dtype=torch.bfloat16)
    conv.short_conv(
        data, taps, cache.transpose(1, 2), positions, table, seq, slots, seq, 0, 1, None, None, None
    )
    a, b = cache[table[0, 127 // page], -2:].flatten().float()
    assert record["history_2"].item() == a and record["history_1"].item() == b
    assert record["history_0"].item() == 3
    assert record["reconstructed_fp32"].item() == (0.25 * a + 0.5 * b + 6.0) / 2
    assert record["rounded"].dtype == torch.bfloat16


@pytest.mark.parametrize("unsplit", [False, True])
def test_parity_split_differences_do_not_mix_layers(monkeypatch, tmp_path, unsplit):
    from vllm_cdna2.io import read

    state = {}

    def launch(q, *args, num_splits):
        length = len(q)
        parts = torch.full((2 * length, 1, 1), float(state["layer"]))
        lse = torch.zeros(1, 2 * length)
        lse[:, length:] = -torch.inf
        if length == 144 and state["layer"] == 5:
            parts[131] += 1
        return parts, lse

    ops = SimpleNamespace(_launch=launch, MINI_PARITY=True)
    attention = SimpleNamespace(
        rel_decode_attention=None,
        gated_rel_attention=None,
        plan_target_decode_attention=lambda: 26,
        plan_decode_attention=lambda: 26,
    )
    conv = SimpleNamespace(short_conv=None)
    monkeypatch.setitem(
        sys.modules, "vllm_cdna2.models.inkling2.backend", SimpleNamespace(attention=attention, sconv=conv)
    )
    monkeypatch.setitem(sys.modules, "vllm_cdna2.kernels.common.attention", SimpleNamespace(attention=ops))
    install(state, lambda *args, **kwargs: None, tmp_path, unsplit=unsplit)
    assert attention.plan_decode_attention() == 26
    assert attention.plan_target_decode_attention() == (0 if unsplit else 26)
    (tmp_path / "compare.ready").touch()
    for positions in [*[torch.tensor([i]) for i in range(128, 143)], torch.arange(144)]:
        for layer in (0, 5):
            state.update(layer=layer, positions=positions)
            splits = attention.plan_target_decode_attention() if len(positions) == 1 else 0
            ops._launch(positions, None, None, None, None, None, num_splits=splits or 1)
    for name in ("split.pt", "split5.pt"):
        captured = torch.load(tmp_path / name, weights_only=True)
        assert captured["decode_splits"] == (1 if unsplit else 26)
    a = read(tmp_path / "split-differences.json")
    b = read(tmp_path / "split5-differences.json")
    assert a["partial"] == a["log2_lse"] == b["log2_lse"] == [0] * 15
    assert b["partial"] == [int(i == 3) for i in range(15)]


def test_replay_uses_only_visible_history():
    from vllm_cdna2.models.inkling2_mini.parity_check import replay

    def capture(q, k, v, bias, gate, sinks, result, **options):
        assert q.shape == (1, 24, 128) and sinks.shape == (1, 24)
        assert options["cache_seqlens"].tolist() == [132]
        assert options["cu_seqlens_q"].tolist() == [0, 1]
        assert bias.shape == (129, 24, 1280)
        assert (bias[0, :, 1024:1168] == 1).all()
        for tensor in (k, v):
            x = tensor.view(-1, 8, 128)
            assert (x[:132] == 1).all() and not x[132:].any()
        result.copy_(gate)
        if options.get("num_splits") == 13:
            result[0, 0] += 1

    shapes = dict(
        q=3072,
        key=144 * 8 * 128,
        value=144 * 8 * 128,
        relative_bias=24 * 144,
        gate=3072,
        sinks=24,
        gated_output=3072,
    )
    inputs = {
        k: dict(decode=torch.ones(1, n, dtype=torch.bfloat16).expand(15, -1)) for k, n in shapes.items()
    }
    op = SimpleNamespace(gated_rel_attention=capture, rel_decode_attention=capture)
    differences = replay(op, torch, inputs, 5, "decode", "cpu")
    assert differences == dict(teacher_1=0, teacher_144=0, decode_1=0, decode_13=1, decode_17=0)


@pytest.mark.parametrize("broken", [False, True])
def test_layer5_history_at_fixed_positions(tmp_path, broken):
    from vllm_cdna2.models.inkling2_mini.parity_check import convolution_history

    def save(name, data):
        torch.save(data, tmp_path / f"5-0-{name}.pt")

    x = torch.zeros(15, 8, dtype=torch.bfloat16)
    x[3, 5] = 0.5
    values = {"decode": x, "teacher": torch.zeros_like(x)}
    save("conv_x", values)
    save("taps", {k: torch.ones(15, 32) for k in values})
    y = {k: v.float() for k, v in values.items()}
    for lag in range(4):
        history = {k: v.roll(lag, 0) for k, v in values.items()}
        for k in values:
            y[k] += history[k].float()
        if broken and lag == 1:
            history["decode"][4, 5] = 0
        save(f"history_{lag}", history)
    save("rounded", {k: (v * (5**-0.5)).bfloat16() for k, v in y.items()})
    report = convolution_history(torch, tmp_path)
    assert report["cache_misses"]["decode"] == [0, int(broken), 0, 0]
    a, b, c = report["positions"].values()
    assert a["history"] == [0] * 4 and b["history"] == [1, 0, 0, 0]
    assert c["replay_misses"] == [int(broken), 0]
    if not broken:
        assert c["history"] == [0, 1, 0, 0]
        assert c["substitution_residuals"] == [1, 0, 1, 1]
