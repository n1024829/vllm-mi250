"""Exercise the full target traversal with synthetic projections, routes and state."""

from types import SimpleNamespace as NS

import pytest
import torch

from vllm_cdna2.models.mistral5_nano import four_reads, layout, model


def test_installed_inventory_and_slot_order(monkeypatch):
    shapes = {k: shape for k, (_, shape, _) in layout.schema() if ".experts." not in k}
    matrices = four_reads.matrices()
    assert len(matrices) == 296
    assert sum(n >= 128 for n, _ in matrices.values()) == 224
    calls = []

    def project(x, weight):
        n, k = weight.shape
        assert x.shape == (4, k)
        calls.append(weight.name)
        return x[:, :1].float().expand(-1, n)

    monkeypatch.setattr(four_reads, "launch", project)

    class Bank:
        serial_projections = True
        tp = 1

        def __getitem__(self, key):
            if key.removesuffix(".weight") in matrices:
                return NS(shape=shapes[key], name=key.removesuffix(".weight"))
            return torch.ones(1).expand(shapes[key])

        def linear(self, x, name, activate=False):
            return x[:, :1].expand(-1, shapes[name + ".weight"][0])

        def partial(self, latent, ids, gains, p):
            assert torch.equal(latent[:, :1], ids)
            return latent

    class Ordered:
        def wide_read(self, streams, *args):
            return streams[:, 0]

        def wide_write(self, streams, update, *args):
            updates.append(update.clone())
            return streams

        def rms(self, mixed, weight):
            return mixed

        def window(self, w, a, row, conv, state):
            assert len(row) == 1
            for suffix in ("wq", "wk", "wv", "w_beta", "w_decay", "wo_gate"):
                value = w.linear(row, a + suffix)
                assert torch.equal(value[:, :1], row[:, :1])
            z = value + state
            return w.linear(z, a + "wo"), conv + 1, z[:, :1]

    bank = Bank()
    bank.ordered = Ordered()
    x = torch.arange(1, 5, dtype=torch.bfloat16)[:, None].expand(4, 3072)
    slots = torch.tensor([4, 2, 1, 3])
    monkeypatch.setattr(model, "_ordered_route", lambda w, p, row: (None, row[:, :1].int()))

    updates = []

    def run(reads):
        updates.clear()
        conv = torch.zeros(5, 3, 1)
        state = torch.arange(5, dtype=torch.bfloat16)[:, None]
        outputs = []
        bank.observer = lambda p, k, streams, ids, cache, meta: outputs.append(ids)
        model.target(
            bank, x, lambda i: ((conv, state), slots if kinds[i] == "M" else None), lambda t: t, four=reads
        )
        assert torch.equal(state[slots, 0], slots + 32 * x[:, 0])
        assert state[0] == 0 and not conv[0].any() and (conv[1:] == 32).all()
        routes = [ids for ids in outputs if ids is not None]
        assert len(routes) == 28 and all(torch.equal(ids, x[:, :1]) for ids in routes)

    kinds = {i: kind for i, kind, _ in layout.layers()}
    run(None)
    baseline = list(updates)
    assert len(baseline) == 72 and not calls
    reads = four_reads.FourReads(bank)
    run(reads)
    reads.finish()
    for a, b in zip(baseline, updates, strict=True):
        assert torch.equal(a, b)
    assert len(calls) == len(set(calls)) == 296 and set(calls) == matrices.keys()
    with pytest.raises(ValueError, match="duplicate"):
        reads.project(x, calls[0])
    with pytest.raises(RuntimeError, match="Incomplete"):
        four_reads.FourReads(bank).finish()
