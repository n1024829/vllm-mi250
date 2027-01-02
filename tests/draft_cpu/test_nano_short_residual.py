"""Exercise the actual target call sequence with small CPU stand-ins for GPU math."""

import sys
from types import SimpleNamespace as Box

import pytest
import torch

from vllm_cdna2.models.mistral5_nano import layout, model
from vllm_cdna2.models.mistral5_nano.short_graph import ShortGraph
from vllm_cdna2.models.mistral5_nano.short_residual import ResidualChain


class Bank(dict):
    tp = 1
    observer = None


@pytest.fixture
def bank(monkeypatch):
    bank = Bank()
    ordered = bank.ordered = Box(reader={}, writer={})
    for key, _ in layout.schema():
        if key.endswith(".writer.write_logit"):
            ordered.writer[key.removesuffix(".writer.write_logit")] = key
        if key.endswith(".read_logit"):
            ordered.reader[key] = key
            bank[key] = Box(data_ptr=lambda key=key: key)
        if key.endswith("norm.weight"):
            bank[key] = object()

    def wide(streams, gain, weight, *, update=None, writer=None):
        output = streams[:, 0].clone()
        if writer is not None:
            assert update.shape == output.shape
            output += 1
        bank.calls.append((gain, weight, writer))
        return (output[:, None].expand(-1, 3, -1) if writer else None), output

    bank.calls = []
    bank.writes = []
    ordered.evidence = Box(record_residual=lambda key, result: bank.writes.append(key))
    ordered.short_graph = ShortGraph(parallel=True, residual=True)
    monkeypatch.setitem(sys.modules, "vllm_cdna2.models.mistral5_nano.ordered_wide", Box(wide=wide))
    for op in ("gdp", "attention", "ffn"):
        monkeypatch.setattr(model, op, lambda w, p, x, *args: x)
    monkeypatch.setattr(model, "routed", lambda w, p, x, reduce: (x, None))
    return bank


def test_fresh_chain_after_failure_and_slot_reuse(bank):
    short = bank.ordered.short_graph

    def execute(value):
        short.calls, short.softmax_calls, short.panel_calls = 32, 8, 80
        return model.target(bank, torch.full((1, 3072), value), lambda i: (None, None), None)

    def abort(*_):
        raise RuntimeError("interrupted after write")

    bank.observer = abort
    with pytest.raises(RuntimeError, match="interrupted"):
        short.forward(lambda: execute(999), capture=True)
    assert not short.active and not short.captures and short.residual_counts is None
    assert len(bank.writes) == 1
    bank.observer = None
    for value, capture in ((5, False), (17, True), (5, True)):
        bank.calls.clear()
        bank.writes.clear()
        result = short.forward(lambda: execute(value), capture=capture)
        assert torch.all(result == value + 72)
        assert short.residual_counts == (72, 101, 72)
        assert len(bank.calls) == len({gain for gain, _, _ in bank.calls}) == 101
        assert [writer for _, _, writer in bank.calls if writer] == [
            key + ".writer.write_logit" for key in bank.writes
        ]
        assert len(bank.writes) == len(set(bank.writes)) == 72
    # Inactive dispatch never consumes a fused result.
    bank.ordered.wide_read = abort
    with pytest.raises(RuntimeError, match="interrupted"):
        execute(99)


@pytest.mark.parametrize("error", ["reader", "norm", "streams", "bank", "writer", "missing", "extra"])
def test_only_the_immediate_matching_consumer(bank, error):
    chain = ResidualChain(bank)
    update = torch.zeros(1, 3072)
    streams = update[:, None].expand(-1, 3, -1)
    first = bank["layers.0.attention_connection.reader.read_logit"]
    chain.wide_read(streams, first, bank["layers.0.attention_norm.weight"], 1.0e-5)
    key = "layers.0.attention_connection"
    with pytest.raises(RuntimeError, match="Nano residual"):
        if error == "writer":
            key = "layers.1.ffn_connection"
        result = chain.wide_write(streams, update, Bank() if error == "bank" else bank, key, 0.1)
        if error == "missing":
            chain.finish()
        if error == "extra":
            chain.wide_write(result, update, bank, key, 0.1)
        chain.wide_read(
            streams if error == "streams" else result,
            first if error == "reader" else bank["layers.1.ffn_connection.reader.read_logit"],
            object() if error == "norm" else bank["layers.1.ffn_norm.weight"],
            1.0e-5,
        )


def test_verification_chain_restarts_with_independent_rows(bank, monkeypatch):
    from vllm_cdna2.models.mistral5_nano.mtp_panels import VerificationPanels

    panels = VerificationPanels(residual=True)
    bank.batch_mtp_gdp = bank.serial_projections = True
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    x = torch.tensor([2, 19])[:, None].expand(2, 3072)

    def body(rows):
        panels.calls = len(panels.plan)
        return model.target(bank, rows, lambda i: (None, None), None)

    with pytest.raises(RuntimeError, match="residual binding"):
        panels.forward(bank, body, x)
    del bank.ordered.short_graph

    def abort(*_):
        raise RuntimeError("interrupted after write")

    bank.observer = abort
    with pytest.raises(RuntimeError, match="interrupted"):
        panels.forward(bank, body, x)
    assert bank.mtp_panels is None and panels.residual_counts is None and len(bank.writes) == 1
    bank.observer = None
    for rows in (x, x.flip(0), x):
        bank.calls.clear()
        bank.writes.clear()
        assert torch.equal(panels.forward(bank, body, rows), rows + 72)
        assert panels.residual_counts == (72, 101, 72) and bank.mtp_panels is None
        assert len(bank.calls) == 101 and len(set(bank.writes)) == 72

    def missing(rows):
        panels.calls = len(panels.plan)
        return rows

    with pytest.raises(RuntimeError, match="residual dispatch"):
        panels.forward(bank, missing, x)
    assert panels.residual_counts is None and panels.warmups == 3 and bank.mtp_panels is None
    bank.ordered.wide_read = abort
    with pytest.raises(RuntimeError, match="interrupted"):
        body(x)


@pytest.mark.parametrize("rows", [0, 3, True, 2.0])
def test_invalid_residual_width(bank, rows):
    with pytest.raises(RuntimeError, match="width"):
        ResidualChain(bank, rows=rows)


@pytest.mark.parametrize("rows,actual", [(1, 2), (2, 1)])
def test_residual_rejects_other_graph_width(bank, rows, actual):
    chain = ResidualChain(bank, rows=rows)
    first = bank["layers.0.attention_connection.reader.read_logit"]
    norm = bank["layers.0.attention_norm.weight"]
    with pytest.raises(RuntimeError, match="reader"):
        chain.wide_read(torch.zeros(actual, 3, 3072), first, norm, 1.0e-5)
    streams = torch.zeros(rows, 3, 3072)
    chain.wide_read(streams, first, norm, 1.0e-5)
    with pytest.raises(RuntimeError, match="writer"):
        chain.wide_write(streams, torch.zeros(actual, 3072), bank, "layers.0.attention_connection", 0.1)
