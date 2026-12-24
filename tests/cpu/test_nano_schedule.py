"""Reproducible isolation checks independent of the allocator and row ordering."""

from random import Random

import pytest

from scripts.nano_schedule import Request, schedule, summarize


@pytest.mark.parametrize("slots", [1, 2, 3, 4, 8, 16, 32])
@pytest.mark.parametrize("adaptive", [False, True])
def test_request_churn(slots, adaptive):
    rng = Random(390 + slots)
    work = []
    for i in range(200):
        arrival = rng.randrange(200)
        prompt = rng.choice([1, 16, 17, 128, 129, 256, 257, 513, 1409, 2049])
        cancel = arrival + rng.randrange(40) if i % 3 == 0 else None
        work.append(Request(prompt, rng.randrange(1, 41), arrival, cancel))
    block = 64
    live = {}
    finished = set()
    last_tick = -1
    for step in schedule(work, slots=slots, budget=128, block=block, adaptive=adaptive, seed=slots):
        assert last_tick < step.tick
        last_tick = step.tick
        for i in step.cancelled:
            assert work[i].cancel == step.tick and i not in finished
            live.pop(i, None)
            finished.add(i)
        assert len({r.request for r in step.rows}) == len(step.rows)
        assert sum(r.end - r.start for r in step.rows) <= 128
        due = {i for i, r in live.items() if r.end >= work[i].prompt}
        assert due == {r.request for r in step.rows if not r.prefill}
        for row in step.rows:
            i = row.request
            request = work[i]
            assert i not in finished and request.arrival <= step.tick
            assert request.cancel is None or step.tick < request.cancel
            if i in live:
                prev = live[i]
                assert row.start == prev.end and row.slot == prev.slot
                assert row.pages[: len(prev.pages)] == prev.pages
            else:
                assert row.start == 0
            assert row.prefill == (row.start < request.prompt)
            assert row.start < row.end <= (request.prompt if row.prefill else row.start + 1)
            assert row.end <= request.prompt + request.output - 1
            assert len(row.pages) == (row.end + block - 1) // block
            live[i] = row
        assert len({r.slot for r in live.values()}) == len(live) <= slots
        pages = [p for row in live.values() for p in row.pages]
        assert len(set(pages)) == len(pages) and all(0 < p <= slots * 64 for p in pages)
        for i in step.completed:
            assert live.pop(i).end == work[i].prompt + work[i].output - 1
            finished.add(i)
    assert not live and finished == set(range(len(work)))


def test_cancel_queued_then_reuse_with_gap():
    work = [Request(1, 4, cancel=2), Request(5, 6, cancel=1), Request(1, 1, 2), Request(1, 1, 500)]
    a, b, c, d = schedule(work, slots=1)
    assert a.rows[0].prefill and not b.rows[0].prefill and b.cancelled == (1,)
    assert c.cancelled == (0,) and c.completed == (2,) and c.rows[0].start == 0
    assert d.tick == 500 and d.rows[0].pages == a.rows[0].pages
    assert list(schedule([])) == []


def test_shared_deadline_preserves_fifo_and_ignores_completed_owner():
    work = [
        Request(1, 1, cancel=2),
        Request(1, 4, cancel=2),
        Request(1, 1, arrival=2, cancel=2),
        Request(1, 1, arrival=1, cancel=2),
        Request(1, 1),
        Request(1, 1),
    ]
    steps = list(schedule(work, slots=1))
    assert [s.rows[0].request for s in steps] == [0, 1, 4, 5]
    assert steps[2].cancelled == (1, 3, 2)
    assert steps[2].completed == (4,) and steps[3].completed == (5,)


def test_avoid_short_tail_without_consuming_decode_budget():
    work = [Request(513, 3)]
    assert [s.rows[0].end for s in schedule(work, adaptive=True)] == [496, 513, 514, 515]
    assert summarize(work)["short_prefills"] == 1
    assert summarize(work, adaptive=True)["short_prefills"] == 0
    for reverse in (False, True):
        work = [Request(4088, 8), Request(64, 64), Request(128, 64), Request(257, 64)]
        if reverse:
            work.reverse()
        for adaptive in (False, True):
            stats = summarize(work, adaptive=adaptive)
            assert stats["decode_4"] >= 2 and stats["tokens"] == 4733


@pytest.mark.parametrize("args", [(1, 4096), (0, 1), (True, 2), (1, 1, 2, 1)])
def test_invalid_request(args):
    with pytest.raises(ValueError):
        Request(*args)


@pytest.mark.parametrize("kwargs", [dict(block=31), dict(slots=5, budget=4), dict(budget=513)])
def test_invalid_geometry(kwargs):
    with pytest.raises(ValueError):
        list(schedule([], **kwargs))
