from types import SimpleNamespace

import pytest

from scripts.nano_wide_graph import WideGraph, next_readers
from vllm_cdna2.models.mistral5_nano.layout import layers


def test_each_writer_has_one_following_consumer():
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
    bank.tp = 2
    with pytest.raises(ValueError):
        WideGraph(bank, "read")
