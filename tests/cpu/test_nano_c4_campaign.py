"""Simulated overlap, cancellation and fresh process evidence gates."""

from types import SimpleNamespace as NS

import pytest

from scripts import nano_c4_campaign as c
from scripts.nano_inputs import INPUTS
from vllm_cdna2.io import read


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


@pytest.mark.parametrize(
    "fault", [None, "states", "extended", "widths", "mixed", "http-four", "http-two", "restore"]
)
def test_fresh_process_gates(monkeypatch, tmp_path, fault):
    args = NS(out=tmp_path / "out", kit=tmp_path, manifest="fixture")
    (tmp_path / "fixture.whl").write_bytes(b"fixture")
    visits = []

    def launch(module, args, stage):
        visits.append(stage)
        result = dict(
            states=["state"],
            extended=["tokens"],
            widths=[2048, 4096, 4096],
            mixed={"width-125": "tokens"},
            stage="complete",
            recovery=stage != fault,
            rollback=stage != fault,
        )
        if stage == "reverse" and fault in result:
            result[fault] = []
        return result

    monkeypatch.setattr(c, "launch", launch)
    if fault:
        with pytest.raises(ValueError):
            c.run(args)
        assert not (args.out / "summary.json").exists()
    else:
        c.run(args)
        assert read(args.out / "summary.json")["passed"] and tuple(visits) == c.STAGES
        with pytest.raises(FileExistsError):
            c.run(args)


def test_reservation(monkeypatch):
    monkeypatch.setattr(c.os, "environ", dict(c.os.environ))
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "3")
    monkeypatch.setenv("VLLM_CDNA2_NANO_FUSION", "invalid")
    c.configure(4)
    assert c.os.environ["ROCR_VISIBLE_DEVICES"] == "3"
    assert c.os.environ["VLLM_CDNA2_NANO_C4"] == "1"
    assert c.os.environ["VLLM_CDNA2_NANO_FUSION"] == "off"
    c.configure(2)
    assert c.os.environ["VLLM_CDNA2_NANO_C4"] == "0"


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("fault", [None, "head", "body"])
def test_chunked_mixed_overlap(monkeypatch, reverse, fault):
    graph = NS(body_replays={4: 0}, head_replays={4: 0})
    expected = read(INPUTS / "reference.json")["cases"]
    prompts = {str(n): [0] * n for n in (125, 2045, 4088)}
    refs = {k: dict(tokens=[0] * 8) for k in prompts}
    monkeypatch.setattr(c, "reset", lambda *_: None)

    def simulate(engine, batch, oracle, tag, *, limit_case):
        assert len(batch) == 4 and list(batch)[0 if reverse else -1] == limit_case
        assert oracle[limit_case] is refs[limit_case]
        # FCFS chunks with running decode requests taking one budget slot per step.
        remaining = {k: len(prompt) for k, prompt in batch.items()}
        decoded = dict.fromkeys(batch, 0)
        while min(decoded.values()) == 0:
            budget = 512
            for k in remaining:
                take = min(budget, remaining[k] or 1)
                budget -= take
                remaining[k] = max(remaining[k] - take, 0)
                if take and not remaining[k]:
                    decoded[k] += 1
        assert all(n + 2 <= len(oracle[k]["tokens"]) for k, n in decoded.items())
        graph.body_replays[4] += int(fault != "body")
        graph.head_replays[4] += int(fault != "head")
        return {k: oracle[k] for k in batch}

    monkeypatch.setattr(c.worker, "simultaneous", simulate)
    args = (None, NS(decode_graph=graph), expected, prompts, refs, reverse)
    if fault:
        with pytest.raises(ValueError, match="mixed C4"):
            c.mixed_batches(*args)
    else:
        assert set(c.mixed_batches(*args)) == set(prompts)
