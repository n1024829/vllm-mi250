"""Small, checkpoint-free diagnostics. No device imports required."""

from pathlib import Path

import pytest
import torch

from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5_nano import stable


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from vllm_cdna2.models.mistral5_nano import gdp_probe

    return gdp_probe


def test_exact_prefixes_and_negative_controls(probe):
    assert probe.check()["exact_cpu"]
    state, q, k, v, beta, decay = probe.fixture()
    before = state.clone()
    ref = probe.prefixes(state, q, k, v, beta, decay)
    assert torch.equal(state, before) and torch.equal(state, ref["memory0"])
    assert ref["readout"].dtype == cpu.BF and ref["readout"].shape == (24, 64)
    _, reverse = cpu.gdp_step(state, q, k.flip(1), v.flip(1), beta.flip(1), decay)
    assert reverse[0, 0, 0] == 7379 / 8192
    assert (ref["memory3"] - reverse).abs().max() == 0.145751953125
    # Simultaneous updates would incorrectly compute all errors from the same state.
    pred = torch.einsum("hvd,hjd->hvj", state, k.float())
    errors = v.float().transpose(1, 2) - pred
    simultaneous = state + torch.einsum("hj,hvj,hjd->hvd", beta, errors, k.float())
    assert simultaneous[0, 0, 0] == 59 / 64
    assert not torch.equal(simultaneous, ref["memory3"])
    _, memory = stable.recurrent(
        state, q, k, v, torch.zeros_like(beta), torch.full_like(decay, -100.0), decay, decay
    )
    assert torch.equal(memory, ref["memory3"])


def test_stage_difference(probe):
    a = torch.zeros(5)
    b = torch.tensor([0.0, -0.25, 0.0, 3.0, 0.0])
    diff = probe.difference(a, b)
    assert diff["unequal"] == 2 and diff["max_abs"] == 3
    assert diff["first"]["flat_index"] == 1 and diff["worst"]["flat_index"] == 3
    assert probe.difference(a, -a)["unequal"] == 5
    with pytest.raises(ValueError, match="Incompatible"):
        probe.difference(a, a.bfloat16())
    with pytest.raises(ValueError, match="Non-finite"):
        probe.difference(a, b.fill_(float("nan")))


def test_rms_boundary(probe):
    from vllm_cdna2.models.mistral5_nano.layer0_probe import read_stages, reciprocal_rms

    # The rounded mean at input 2061. Test the actual cast separately
    # from the device-dependent native rsqrt.
    d = torch.tensor([6.033049885445507e-06]) + 1e-5
    lo, hi = (reciprocal_rms(d, m) for m in ("split", "direct"))
    assert torch.nextafter(lo, torch.full_like(lo, torch.inf)).equal(hi)
    assert (lo * -0.000274658203125 * 0.78125).bfloat16().item() == -0.053466796875
    assert (hi * -0.000274658203125 * 0.78125).bfloat16().item() == -0.0537109375
    x = torch.arange(36).view(2, 3, 6).bfloat16()
    args = x, torch.zeros(3), torch.ones(6), 1e-5
    assert torch.equal(read_stages(*args, "native")["x"], cpu.wide_read(*args))


def test_capture_retains_real_cache_and_fresh_state(probe, monkeypatch):
    from vllm_cdna2.models.mistral5_nano import weights
    from vllm_cdna2.models.mistral5_nano.layer0_probe import (
        ATTN,
        PREFIX,
        capture,
        compare_rows,
        fixed_stages,
        fixed_updates,
    )

    sizes = dict(wq=3072, wk=9216, wv=4608, w_beta=72, w_decay=24, wo_gate=1536, wo=8)

    def linear(self, x, name):
        width = sizes[name.rsplit(".", 1)[1]]
        return x[:, :1].repeat(1, width)

    monkeypatch.setattr(weights.Bank, "linear", linear)
    w = {
        PREFIX + "attention_connection.reader.read_logit": torch.zeros(3),
        PREFIX + "attention_norm.weight": torch.ones(8),
        PREFIX + "attention_connection.writer.write_logit": torch.ones(3),
        PREFIX + "attention_connection.writer.discount.retention_logit": torch.zeros(3),
        ATTN + "decay.A_log": torch.zeros(24),
        ATTN + "decay.dt_bias": torch.zeros(24),
        ATTN + "o_norm.weight": torch.ones(1536),
    }
    for part in "qkv":
        w[ATTN + part + "_conv1d.weight"] = torch.ones(sizes["w" + part], 4).bfloat16()
    x = torch.arange(1, 25).reshape(3, 8).bfloat16()
    rows, trace = capture(w, x, 2, "ordered")
    assert [len(z["residual"]) for z in trace] == [2, 1]
    assert torch.equal(rows[1]["memory"], rows[2]["initial"])
    assert rows[1]["memory"].any() and not rows[0]["initial"].any()
    assert not fixed_stages(rows[1], w)
    assert torch.equal(fixed_updates(rows[1], "cpu")["memory3"], rows[1]["memory"])
    repeat, _ = capture(w, x, 2, "ordered", fixed=rows)
    assert not any(compare_rows(rows, repeat))
    with pytest.raises(ValueError):
        compare_rows(rows, repeat[:-1])


def test_archive_requires_matched_decisions_and_layers(probe, tmp_path):
    from vllm_cdna2.io import digest, save, sha
    from vllm_cdna2.models.mistral5_nano.layer0_study import CASES, PLAN_SHA256, archive, layers

    trace = tmp_path / "trace-json.json"
    summary = tmp_path / "summary.json"
    rows = [dict(layer=i, residual=["a"] * n) for n in (4, 1, 1) for i, _, _ in layers()]
    save(trace, rows)
    c = dict(reference_cases="frozen", tokens=dict(json=[1, 2]))
    observed = dict(tokens=[1, 2])
    r = dict(
        plan=PLAN_SHA256,
        reference_cases="frozen",
        prompts=digest(CASES),
        device_execution=True,
        depth=0,
        trace=True,
        serial_projections=True,
        precise_bf16=False,
        precise_gdp=False,
        nano_math="ordered",
        traces=dict(json=sha(trace)),
        passes=[dict(results=dict(json=observed))],
    )
    save(summary, r)
    assert archive(tmp_path, "ordered", c)["trace"] == rows[::44]
    with pytest.raises(ValueError, match="Mismatched"):
        archive(tmp_path, "precise", c)
    observed["tokens"][1] = 3
    save(summary, r)
    with pytest.raises(ValueError, match="history"):
        archive(tmp_path, "ordered", c)
    observed["tokens"][1] = 2
    rows[45]["layer"] = 0
    save(trace, rows)
    save(summary, r)
    with pytest.raises(ValueError, match="Mismatched"):
        archive(tmp_path, "ordered", c)
    r["traces"]["json"] = sha(trace)
    save(summary, r)
    with pytest.raises(ValueError, match="Incomplete"):
        archive(tmp_path, "ordered", c)
