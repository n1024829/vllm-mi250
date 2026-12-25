"""Simulated overlap, cancellation and fresh process evidence gates."""

from types import SimpleNamespace as NS

import pytest

from scripts.nano_inputs import INPUTS
from vllm_cdna2.io import read
from vllm_cdna2.models.mistral5_nano import isolation as c


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("fault", [None, "stale", "wrong", "score", "missing"])
def test_refill(monkeypatch, reverse, fault):
    refs = read(INPUTS / "reference.json")["cases"]
    monkeypatch.setattr(c.worker, "sampling", lambda n: n)
    live = {}

    def add(rid, prompt, cap):
        assert len(live) < 4
        live[rid] = (prompt["prompt_token_ids"], cap, 0)

    def abort(ids):
        assert len(ids) == 3
        if fault != "stale":
            for rid in ids:
                del live[rid]

    def step():
        batch = []
        for rid, (prompt, cap, count) in list(live.items()):
            name = rid.split("-")[1]
            row = refs[name]
            count += 1
            refill = rid.startswith("refill")
            tokens = row["tokens"][:count]
            if refill and fault == "missing":
                del live[rid]
                continue
            if refill and fault == "wrong":
                tokens[0] += 1
            scores = [
                {v: NS(logprob=row["scores"][i] + int(refill and fault == "score"))}
                for i, v in enumerate(tokens)
            ]
            out = NS(token_ids=tokens, finish_reason=row["finish"], logprobs=scores)
            batch.append(NS(request_id=rid, prompt_token_ids=prompt, outputs=[out], finished=count == cap))
            if count == cap:
                del live[rid]
            else:
                live[rid] = (prompt, cap, count)
        return batch

    engine = NS(add_request=add, step=step, abort_request=abort, has_unfinished_requests=lambda: bool(live))
    names = c.NAMES[::-1] if reverse else c.NAMES
    if fault:
        with pytest.raises(ValueError):
            c.drain_refill(engine, refs, names)
    else:
        assert c.drain_refill(engine, refs, names) == dict(cancelled=3, overlap=True, completed=sorted(names))


def test_permuted_states():
    serial = [{layer: [[i]] for layer in range(40)} for i in range(4)]
    batch = {layer: [[3, 1, 2, 0]] for layer in range(40)}
    c.compare_states(serial, batch, steps=1)
    batch[17][0][2] = 1
    with pytest.raises(ValueError, match="State drift"):
        c.compare_states(serial, batch, steps=1)
    del batch[17]
    with pytest.raises(ValueError, match="Missing layers"):
        c.compare_states(serial, batch, steps=1)
