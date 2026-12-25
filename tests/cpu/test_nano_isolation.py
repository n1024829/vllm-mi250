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


@pytest.mark.parametrize("count", [1, 2, 4])
def test_host_timing(monkeypatch, count):
    monkeypatch.setattr(c.worker, "sampling", lambda n: n)
    live = {}

    def add(rid, prompt, cap):
        live[rid] = prompt["prompt_token_ids"]

    steps = iter((1, 2, 3))

    def step():
        n = next(steps)
        replies = []
        for rid, ids in list(live.items()):
            done = n == ids[0]
            out = NS(token_ids=[1] * n, logprobs=[{1: NS(logprob=-1)}] * n, finish_reason="length")
            replies.append(NS(request_id=rid, prompt_token_ids=ids, finished=done, outputs=[out]))
            if done:
                del live[rid]
        return replies

    e = NS(has_unfinished_requests=lambda: bool(live), add_request=add, step=step)
    prompts = {str(i): [2 + i % 2] for i in range(count)}
    refs = {k: dict(tokens=[1] * n, scores=[-1] * n, finish="length") for k, (n,) in prompts.items()}
    row = c.timed_overlap(e, prompts, refs, "burst", clock=iter([10, 12, 13, 14]).__next__)
    assert row["output_tps"] == sum(p[0] for p in prompts.values()) / (3 if count == 1 else 4)
    assert all(v["ttft"] == 2 and v["decode_tps"] == 1 for v in row["users"].values())


def test_mapped_cache_is_distinct_from_logical_views():
    mapped = NS(physical_bytes=128, num_committed_blocks=2)
    driver = NS(worker=NS(model_runner=NS(extensible_kv_cache=mapped)))
    engine = NS(model_executor=NS(driver_worker=driver))
    layer = NS(pool=lambda: NS(cache=NS(numel=lambda: 1024, element_size=lambda: 2)))
    target = NS(cache_layers={1: layer})
    torch = NS(
        cuda=NS(
            synchronize=lambda: None,
            mem_get_info=lambda: (300, 1000),
            max_memory_allocated=lambda: 500,
            max_memory_reserved=lambda: 550,
            memory_reserved=lambda: 510,
            memory_allocated=lambda: 480,
        )
    )
    result = c.accounting(target, torch, engine=engine)
    assert result["logical_view_bytes"] == 2048
    assert result["mapped_cache_bytes"] == 128
    mapped.physical_bytes = 701
    with pytest.raises(ValueError, match="committed cache"):
        c.accounting(target, torch, engine=engine)


def test_rows_can_move_only_between_steps():
    serial = [{j: [[i], [i + 4]] for j in range(40)} for i in range(4)]
    batch = {j: [[3, 1, 2, 0], [4, 5, 6, 7]] for j in range(40)}
    c.compare_states(serial, batch, steps=2)
    batch[17][1].reverse()
    with pytest.raises(ValueError, match="State drift"):
        c.compare_states(serial, batch, steps=2)
    batch[17][1].pop()
    with pytest.raises(ValueError, match="row count"):
        c.compare_states(serial, batch, steps=2)


def test_full_capacity_forces_only_the_measured_length(monkeypatch):
    prompts = c.capacity_prompts()
    assert prompts["english"] == c.q.boundaries()[:3968]
    assert all(len(ids) == 3968 and ids[0] == 1 for ids in prompts.values())
    assert len({tuple(ids) for ids in prompts.values()}) == 4
    expected = {name: dict(tokens=[2] * 128, scores=[-0.1] * 128, finish="length") for name in prompts}
    sampling = []
    monkeypatch.setattr(c.worker, "sampling", lambda n, ignore_eos=False: sampling.append((n, ignore_eos)))
    live = {}

    def add(rid, prompt, params):
        live[rid] = prompt["prompt_token_ids"]

    steps = iter(range(1, 129))

    def step():
        n = next(steps)
        batch = []
        for rid, ids in list(live.items()):
            out = NS(token_ids=[2] * n, logprobs=[{2: NS(logprob=-0.1)}] * n, finish_reason="length")
            batch.append(NS(request_id=rid, prompt_token_ids=ids, outputs=[out], finished=n == 128))
            if n == 128:
                del live[rid]
        return batch

    engine = NS(has_unfinished_requests=lambda: bool(live), add_request=add, step=step)
    times = iter(range(129))
    result = c.timed_overlap(engine, prompts, expected, "long", clock=lambda: next(times), capacity=True)
    assert result["output_tps"] == 4 and sampling == [(128, True)] * 4
    expected["english"]["finish"] = "stop"
    with pytest.raises(ValueError, match="four complete"):
        c.timed_overlap(engine, prompts, expected, "short", clock=None, capacity=True)
