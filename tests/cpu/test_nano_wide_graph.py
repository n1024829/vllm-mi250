import sys
from types import SimpleNamespace

import pytest

from scripts.nano_wide_graph import WideGraph, next_readers
from vllm_cdna2.models.mistral5_nano.layout import layers


def layer_calls():
    sequence = []
    for i, k, moe in layers():
        p = f"layers.{i}."
        if moe:
            sequence.append(
                ("read", p + "shortcut_moe_reader.read_logit", p + "shortcut_moe_pre_norm.weight")
            )
        if k != "-":
            sequence.append(
                ("read", p + "attention_connection.reader.read_logit", p + "attention_norm.weight")
            )
            sequence.append(("write", p + "attention_connection"))
        if moe or k == "-":
            sequence.append(("read", p + "ffn_connection.reader.read_logit", p + "ffn_norm.weight"))
            sequence.append(("write", p + "ffn_connection"))
    sequence.append(("read", "wide_residual_readout.read_logit", "norm.weight"))
    return sequence


def test_each_writer_has_one_following_consumer():
    sequence = layer_calls()
    links = next_readers()
    assert len(links) == 72 and len(sequence) == 173
    for x, y in zip(sequence, sequence[1:]):
        if x[0] == "write":
            assert y == ("read", *links[x[1]])


def test_require_full_tp1_bank_and_prior_capture():
    bank = SimpleNamespace(tp=1, ordered=SimpleNamespace(reader=range(101), writer=next_readers()))
    hook = WideGraph(bank, "write-read")
    with pytest.raises(ValueError, match="Replay"):
        hook.note_replays(1)
    with pytest.raises(ValueError):
        WideGraph(bank, "write")
    with pytest.raises(ValueError):
        WideGraph(bank, "read")
    bank.tp = 2
    with pytest.raises(ValueError):
        WideGraph(bank, "read")


@pytest.mark.parametrize("rows", [0, 2, 3, 5, True, 4.0])
def test_no_speculative_or_invalid_graph_rows(rows):
    with pytest.raises(ValueError, match="graph rows"):
        WideGraph(None, "original", rows=rows)


@pytest.mark.parametrize("rows", [1, 4])
@pytest.mark.parametrize("mode", ["original", "write-read"])
def test_wide_body_uses_only_the_immediate_reader(monkeypatch, rows, mode):
    calls = layer_calls()
    values = {key: SimpleNamespace(data_ptr=lambda key=key: key) for event in calls for key in event[1:]}
    writes = {key: object() for key in next_readers()}
    readers = {evt[1]: object() for evt in calls if evt[0] == "read"}
    recorded = []
    observed = []

    def streams():
        return SimpleNamespace(shape=(rows, 3, 3072))

    def activation():
        return SimpleNamespace(shape=(rows, 3072))

    def wide(current, gain, weight, *, update=None, writer=None):
        out = activation()
        observed.append((gain, weight, out))
        if writer is not None:
            assert update.shape == out.shape
            return streams(), out
        return None, out

    def stock_read(current, logits, weight, eps):
        return activation()

    def stock_write(current, update, bank, key, limit):
        return streams()

    ordered = SimpleNamespace(
        reader=readers,
        writer=writes,
        wide_read=stock_read,
        wide_write=stock_write,
        evidence=SimpleNamespace(record_residual=lambda k, v: recorded.append((k, v))),
    )

    class Bank:
        tp = 1

        def __getitem__(self, key):
            return values[key]

    bank = Bank()
    bank.ordered = ordered
    capturing = False
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_current_stream_capturing=lambda: capturing)),
    )
    monkeypatch.setitem(
        sys.modules, "vllm_cdna2.models.mistral5_nano.ordered_wide", SimpleNamespace(wide=wide)
    )
    hook = WideGraph(bank, mode, rows=rows)

    def body(buf):
        current = streams()
        for event, *args in calls:
            if event == "read":
                key, norm = args
                result = ordered.wide_read(current, bank[key], bank[norm], 1.0e-5)
                if mode != "original":
                    gain, weight, out = observed[-1]
                    assert gain is readers[key] and weight is bank[norm] and result is out
            else:
                current = ordered.wide_write(current, activation(), bank, args[0], 0.1)
                if mode == "write-read":
                    assert recorded[-1][0] == args[0] and recorded[-1][1] is current

    run = hook.bind(body)
    with pytest.raises(ValueError, match="graph shape"):
        run(SimpleNamespace(shape=(5 - rows, 3072)))
    for capturing in (False, True):
        recorded.clear()
        observed.clear()
        run(activation())
        assert len(observed) == (0 if mode == "original" else 101)
        assert len(recorded) == (72 if mode == "write-read" else 0)
        assert ordered.wide_read is stock_read and ordered.wide_write is stock_write
    assert hook.warmups == hook.captures == 1

    def wrong_next(buf):
        key = next(iter(writes))
        current = ordered.wide_write(streams(), activation(), bank, key, 0.1)
        ordered.wide_read(current, object(), object(), 1.0e-5)

    if mode == "write-read":
        with pytest.raises(ValueError, match="Wrong next reader"):
            hook.bind(wrong_next)(activation())
        assert ordered.wide_read is stock_read and ordered.wide_write is stock_write
