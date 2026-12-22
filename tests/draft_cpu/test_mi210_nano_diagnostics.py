from types import SimpleNamespace

import pytest
import torch

from scripts import mi210_nano_diagnostics as probe
from vllm_cdna2.models.mistral5_nano import candidate, decode_graph


def test_word_drift_and_rollback():
    calls = []

    def run(enabled):
        calls.append(enabled)
        return {"state": torch.tensor([-0.0 if enabled else 0.0])}

    assert not probe.compare(torch, "injected", run, lambda **kw: None)
    assert calls == [False, True, False]
    with pytest.raises(RuntimeError, match="Rollback"):
        probe.compare(torch, "injected", lambda _: run(len(calls) == 5), lambda **kw: None)


def test_graph_fixture(monkeypatch):
    class Frozen:
        def __init__(self, *, warmup):
            assert warmup
            self.fn = None
            self.warm = False
            self.calls = 0

        def run(self, fn, x):
            if not self.warm:
                self.warm = True
                return fn(x)
            self.fn = self.fn or fn
            self.calls += 1
            return self.fn(x)

    stream = SimpleNamespace(synchronize=lambda: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(decode_graph, "Replay", Frozen)
    # M2.29 generalises the predicate. The original diagnostic stays strictly single-row.
    if hasattr(decode_graph, "decode_rows"):
        monkeypatch.setattr(
            decode_graph, "decode_rows", lambda x, maximum: maximum == 1 and x.shape == (1, 3072)
        )
    else:
        monkeypatch.setattr(decode_graph, "single_row", lambda x: x.shape == (1, 3072))

    def check(**kwargs):
        pass

    for slot in (1, 2):

        def run(enabled):
            return probe.graph(torch, check, enabled, slot, "cpu")

        assert probe.compare(torch, "slots", run, check)


def test_sparse_fixture():
    batch, pages, (q, kv, iq, key, weights) = probe.attention_fixture(torch)
    pages.write(batch, key, kv)
    ids = pages.select(batch, iq, weights)
    assert ids[-2].tolist() == [2048, *range(2047)]
    assert pages.cache[0].eq(255).all()
    blocks, offsets, pad, live = candidate.locations(pages, batch, ids, 0, 2048, packed=True)
    assert torch.equal(live.sum(1), batch.ends.clamp_max(2048))
    assert pad.nonzero().flatten().tolist() == [16]
    assert live[7].sum() == 256 and live[8].sum() == 257
    assert blocks[8, 256] == 1 and offsets[8, 256] == 0
    assert pages.kv[1, 1:].eq(255).all()
