"""Small CPU controls for the offline MI210 Flash candidate."""

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from vllm_cdna2.models.mistral5_flash import history, ordered, stream


@pytest.mark.parametrize("width", [1536, 2560, 5632, 7168, 8192, 11264, 22528])
def test_panel_boundaries(width):
    x = torch.ones(1, width, dtype=torch.bfloat16)
    w = torch.ones(9, width, dtype=x.dtype)
    widths = []

    def partial(a, b):
        widths.append(a.size(1))
        return a.float() @ b.float().T

    out = ordered.panels(x, w, partial)
    assert widths == [4096] * (width // 4096) + ([width % 4096] if width % 4096 else [])
    assert out.dtype == torch.float32 and (out == width).all()


def test_panel_sum_retains_fp32_until_final_cast():
    x = torch.ones(1, 5632, dtype=torch.bfloat16)
    w = torch.zeros_like(x)
    w[0, 0], w[0, 1], w[0, 4096] = 256, 1, -256
    assert ordered.panels(x, w, lambda a, b: a.float() @ b.float().T).item() == 1
    with pytest.raises(ValueError):
        ordered.panels(x.float(), w, None)


def example(tmp_path):
    cfg = dict(
        hybrid_layer_pattern="-",
        n_layers=1,
        norm_eps=1e-5,
        squared_relu_tanh_clamp_scale=16.0,
        residual=dict(wide_residual=dict(retention=dict(max_forget=0.5))),
    )
    eye = torch.eye(32, dtype=torch.bfloat16)
    values = {
        "norm.weight": eye.new_ones(32),
        "wide_residual_readout.read_logit": eye.new_zeros(3),
        "layers.0.ffn_connection.reader.read_logit": eye.new_zeros(3),
        "layers.0.ffn_connection.writer.write_logit": eye.new_zeros(3),
        "layers.0.ffn_connection.writer.discount.retention_logit": eye.new_zeros(3),
        "layers.0.ffn_norm.weight": eye.new_ones(32),
        "layers.0.ffn.ffn.w1.weight": eye.repeat(9, 1),
        "layers.0.ffn.ffn.w2.weight": eye.repeat(1, 9),
    }
    bank = SimpleNamespace(core=values, local=values, root=tmp_path, verified={}, fetched=0)
    weights = {k: eye for k in stream.store.VOCAB}
    model = history.Flash(bank, cfg, eye)
    tokens, hidden, rows = history.generate(model, [1, 3], 3, eye)
    trace = dict(prompt_ids=[1, 3], rows=rows, tokens=tokens, ranges={})
    data = cfg, weights, bank, trace, hidden
    path = tmp_path / "layers.safetensors"
    stream.capture(data, path, "example")
    return data, load_file(path)


def test_generate_and_audit_each_layer(tmp_path):
    data, reference = example(tmp_path)
    result = stream.generate(data, reference, "cpu")
    assert result["decisions"] == 3
    assert len(result["positions"]) == 4
    assert all(r["max_layer_l2"] == 0 for r in result["positions"])


@pytest.mark.parametrize("change", ["layer", "route", "token", "range", "hidden", "score"])
def test_stream_stops_on_drift(tmp_path, change):
    data, reference = example(tmp_path)
    _, _, bank, trace, hidden = data
    match change:
        case "layer":
            reference["1.0"].zero_()
        case "route":
            trace["rows"][1]["routes"] = "stale"
        case "token":
            trace["rows"][1]["token"] = 4
        case "range":
            bank.fetched = 1
        case "hidden":
            hidden[-1].zero_()
        case "score":
            trace["rows"][-1]["reference"] += 1
    with pytest.raises(ValueError):
        stream.generate(data, reference, "cpu")


def test_route_failure_reports_order_or_membership_and_previous_drift():
    errors = [dict(relative_l2=0.0, max_abs=0.0), dict(relative_l2=0.002, max_abs=0.5)]
    stream.check_route("0.23", [2, 3], [2, 3], errors)
    with pytest.raises(ValueError, match=r"0\.23 .*order.*index 1.*0\.002"):
        stream.check_route("0.23", [3, 2], [2, 3], errors)
    with pytest.raises(ValueError, match=r"membership.*index None"):
        stream.check_route("0.23", [2, 4], [2, 3], [])


def test_target_study_checks_every_captured_residual(tmp_path):
    from vllm_cdna2.models.mistral5_flash import study

    data, reference = example(tmp_path)
    result = study.run_target(data, reference)
    assert result["layers"] == 4
    assert result["metrics"]["ffn_tree"]["max_l2"] < 1e-5
    reference["1.0"].zero_()
    with pytest.raises(ValueError, match="Changed residual"):
        study.run_target(data, reference)


def test_live_draft_is_opt_in_and_bound_to_target_generation(tmp_path):
    from tests.draft_cpu.test_flash_replay import tiny
    from vllm_cdna2.models.mistral5_flash import verification

    data, layers = example(tmp_path)
    cfg, weights, _, trace, hidden = data
    draft_cfg, draft_weights = tiny()
    cfg.update({k: v for k, v in draft_cfg.items() if k not in cfg})
    weights.update(draft_weights)
    controls = verification.Checks()
    frozen = verification.verify(trace, hidden, weights, cfg, controls)
    expected = stream.digest(frozen["depths"])
    baseline = stream.generate(data, layers, "cpu")
    result = stream.generate(
        data, layers, "cpu", draft_controls=(verification.Checks(controls.values), expected)
    )
    assert result.pop("live_draft")["depths"] == frozen["depths"]
    assert result == baseline
    with pytest.raises(ValueError, match="Changed live verification"):
        stream.generate(data, layers, "cpu", draft_controls=(verification.Checks(controls.values), "stale"))
    controls.values["draft.1.2.0.ids"].add_(1)
    with pytest.raises(ValueError, match="Changed ordered draft route"):
        stream.generate(data, layers, "cpu", draft_controls=(verification.Checks(controls.values), expected))


def test_pinned_capture_checks_each_position_and_the_original_route_digest(tmp_path):
    data, original = example(tmp_path)
    output = tmp_path / "pinned.safetensors"
    stream.capture(data, output, "example", pinned=True)
    actual = load_file(output)
    assert original.keys() == actual.keys()
    assert all(torch.equal(actual[k], t) for k, t in original.items())
    data[3]["rows"][1]["routes"] = "wrong"
    with pytest.raises(ValueError, match="CPU trace mismatch at 1"):
        stream.capture(data, tmp_path / "bad.safetensors", "example", pinned=True)


def test_pinned_cpu_panel_order_and_tail():
    from vllm_cdna2.models.mistral5_flash.pinned_cpu import panel_dot

    w = torch.zeros(3, 1536, dtype=torch.bfloat16)
    w[:, 0] = 1
    w[0, 2:4] = torch.tensor([2**-28, -1])
    w[1, 1024:1026] = torch.tensor([2**-28, -1])
    w[2, -1] = -1
    assert panel_dot(torch.ones_like(w[0]), w).tolist() == [2**-28, 0, 0]
    with pytest.raises(ValueError, match="paired"):
        panel_dot(w[0, 1:], w[:, 1:])


def test_pinned_cpu_attention_uses_sixteen_lanes():
    from vllm_cdna2.models.mistral5_flash import aligned, pinned_cpu

    gen = torch.Generator().manual_seed(103)
    q, k, v = [torch.randn(n, 256, generator=gen).bfloat16() for n in (32, 10, 10)]
    for length in (1, 2, 3, 7, 8, 9, 10):
        scores = aligned._scores(q, k[:length], 16)
        expected = ((scores / 16).softmax(-1) @ v[:length].float()).bfloat16()
        assert torch.equal(pinned_cpu.Arithmetic.attention(q, k[:length], v[:length]), expected)
