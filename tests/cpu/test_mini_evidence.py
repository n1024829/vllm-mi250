"""Synthetic, private-input-free regression checks for the supplementary audit."""

import json
import sys
from copy import deepcopy

import pytest

from scripts import mini_evidence as audit
from vllm_cdna2.io import digest, read, save, save_rows


def sample(directory):
    data = [
        dict(
            time=i + 1,
            hbm_devices=[
                dict(bus="selected", used_bytes=60 + i, total_bytes=100),
                dict(bus="other", used_bytes=99, total_bytes=100),
            ],
        )
        for i in range(3)
    ]
    save_rows(directory / "hbm.jsonl", data)
    return data


@pytest.mark.parametrize("fault", ["absent", "duplicate", "short", "over", "capacity", "time", "boolean"])
def test_allocated_telemetry(tmp_path, fault):
    entries = sample(tmp_path)
    summary = audit.memory(tmp_path, "selected")
    assert summary["peak_bytes"] == 62 and summary["last_minus_first_bytes"] == 2
    assert "selected" not in str(summary)
    device = entries[1]["hbm_devices"][0]
    if fault == "absent":
        device["bus"] = "other"
    if fault == "duplicate":
        entries[1]["hbm_devices"].append(device)
    if fault == "short":
        entries = entries[:1]
    if fault == "over":
        device["used_bytes"] = 101
    if fault == "capacity":
        device["total_bytes"] = 101
    if fault == "time":
        entries[1]["time"] = 1
    if fault == "boolean":
        device["used_bytes"] = True
    save_rows(tmp_path / "hbm.jsonl", entries)
    with pytest.raises(audit.Invalid):
        audit.memory(tmp_path, "selected")


def cohort(phase, seed, prompts, cap):
    return dict(
        phase=phase,
        seed=seed,
        clients=len(prompts),
        aggregate_tps=20,
        history={digest(p): [3, 7] for p in prompts},
        requests=[
            dict(
                prompt=digest(p),
                output=digest([p[0]] * cap),
                finish="length",
                tokens=cap,
                ttft=0.2,
                elapsed=1,
                decode_tps=10,
            )
            for p in prompts
        ],
    )


def test_completion_counts_can_hide_a_lost_prompt():
    a = cohort("natural-4-0", 181211, [[i] for i in range(4)], 64)
    b = deepcopy(a)
    a["requests"][0]["finish"] = "stop"
    b["requests"][1]["finish"] = "stop"
    with pytest.raises(audit.Invalid, match="Lost"):
        audit.paired(a, b, fusion=False)
    b = deepcopy(a)
    b["history"][digest([0])] = [2, 7]
    assert not audit.paired(a, b, fusion=False)
    with pytest.raises(audit.Invalid, match="work"):
        audit.paired(a, b, fusion=True)


@pytest.mark.parametrize("fusion", [True, False])
def test_paired_cli_preserves_orders_and_privacy(tmp_path, monkeypatch, capsys, fusion):
    arms = ["control", "A"] if fusion else ["greedy", "probabilistic"]
    for i in (0, 1):
        seed = 7 if fusion else 181211 + i
        order = arms[::-1] if i else arms
        save(tmp_path / f"order-{i}.json", dict(order=order, seed=seed, assessment=dict(blocking=[])))
        prompts = [[j] for j in range(12 if fusion else 8)]
        if i:
            prompts.reverse()
        for arm in arms:
            folder = tmp_path / f"{i}-{arm}"
            sample(folder)
            if not fusion:
                for j in range(4):
                    for label in ("before", "after"):
                        phase = f"{label}-{j}"
                        stream(folder, phase, seed, [[151 + j] * 128], 64, None)
            for n in [1, 2, 4] if fusion else [1, 4]:
                for repeat in range(2):
                    for j in range(len(prompts) // n):
                        phase = (
                            f"app-{n}-{repeat}-{j}" if fusion else f"{('fixed', 'natural')[repeat]}-{n}-{j}"
                        )
                        stream(folder, phase, seed, prompts[n * j : n * (j + 1)], 32, None)
    monkeypatch.setattr(
        sys, "argv", ["audit", "fusion" if fusion else "sampler", str(tmp_path), "--bus", "selected"]
    )
    audit.main()
    output = capsys.readouterr().out
    result = json.loads(output)
    assert not result["merge_eligible"] and "selected" not in output and digest([0]) not in output
    assert [o["order"] for o in result["orders"]] == [arms, arms[::-1]]
    assert result["orders"][0]["metrics"]["app-4" if fusion else "fixed-4"]["groups"] == (6 if fusion else 2)
    path = tmp_path / ("1-A/app-4-0-1.json" if fusion else "1-greedy/after-2.json")
    data = read(path)
    data["requests"][0]["ttft"] = 0.01
    save(path, data)
    with pytest.raises(SystemExit, match="timing"):
        audit.main()
    data["requests"][0]["ttft"] = 1
    data["requests"][0]["output"] = digest("different")
    save(path, data)
    with pytest.raises(SystemExit, match="drift"):
        audit.main()
    path.write_text("sensitive", encoding="utf8")
    with pytest.raises(SystemExit, match="malformed") as exc:
        audit.main()
    assert "sensitive" not in str(exc.value) and str(tmp_path) not in str(exc.value)


def stream(directory, phase, seed, prompts, cap, hits):
    receipt = cohort(phase, seed, prompts, cap)
    receipt["aggregate_tps"] = len(prompts) * cap / 3
    for request in receipt["requests"]:
        request.update(ttft=1, elapsed=3, decode_tps=cap - 1)
    save(directory / f"{phase}.json", receipt)
    data = [
        dict(
            prompt_token_ids=p,
            output_token_ids=[p[0]] * cap,
            cached_tokens=hits,
            done=True,
            first_event_tokens=1,
            events=2,
            finish="length",
            start=1,
            first=2,
            last=3,
            end=4,
            prompt_tokens=len(p),
            completion_tokens=cap,
        )
        for p in prompts
    ]
    if hits is None:
        for row in data:
            del row["cached_tokens"]
    save(directory / f"{phase}-private.json", data)
    return data


def test_natural_streams_may_stop_at_different_lengths(tmp_path):
    raw = stream(tmp_path, "natural", 123, [[1], [2]], 32, None)
    data = read(tmp_path / "natural.json")
    raw[1].update(output_token_ids=[2] * 8, finish="stop", completion_tokens=8)
    data["requests"][1].update(output=digest([2] * 8), tokens=8, finish="stop", decode_tps=7)
    data["aggregate_tps"] = 40 / 3
    save(tmp_path / "natural.json", data)
    save(tmp_path / "natural-private.json", raw)
    assert audit.verified(tmp_path, "natural", 123, 2) == data
    raw[1]["first_event_tokens"] = 2
    save(tmp_path / "natural-private.json", raw)
    with pytest.raises(audit.Invalid, match="drift"):
        audit.verified(tmp_path, "natural", 123, 2)


def test_recompute_overlapping_timing(tmp_path):
    stream(tmp_path, "read", 123, [[1] * 64, [2] * 64], 32, 32)
    path = tmp_path / "read.json"
    data = read(path)
    data["aggregate_tps"] *= 2
    save(path, data)
    with pytest.raises(audit.Invalid, match="throughput"):
        audit.private(tmp_path, "read", 123, 2, 32)
    raw = stream(tmp_path, "read", 123, [[1] * 64, [2] * 64], 32, 32)
    raw[1].update(start=3, first=4, last=5, end=6)
    save(tmp_path / "read-private.json", raw)
    with pytest.raises(audit.Invalid, match="overlap"):
        audit.private(tmp_path, "read", 123, 2, 32)


def test_retry_only_missing_answer(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "BASE", 64)
    record = dict(phase="cold-0", index=0, attempt=2)
    row = dict(prompt_token_ids=[0] * 64, output_token_ids=[1] * 32)
    stream(tmp_path, "cold-0-recall-1", 11200, [[0] * 64], 32, 32)
    ok = audit.recall(tmp_path, record, 1200, 0, row, lambda ids: "missing" if ids[0] else audit.CODES[0])
    assert ok["cached_tokens"] == 32
    with pytest.raises(audit.Invalid, match="explicit"):
        audit.recall(tmp_path, record, 1200, 0, row, lambda ids: "111111")
    record["attempt"] = 1
    for answer in ("", audit.CODES[1], audit.CODES[0] + " 111111"):
        with pytest.raises(audit.Invalid, match="final answer"):
            audit.recall(tmp_path, record, 1200, 0, row, lambda _: answer)


def test_chat_replays_actual_answers(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "BASE", 64)
    d = tmp_path / "forward"
    sample(d)
    prompts = [[i] * 64 for i in range(2)]
    records = []
    for i, prompt in enumerate(prompts):
        stream(d, f"cold-{i}", 1200 + i, [prompt], 32, 0)
        records.append(dict(phase=f"cold-{i}", index=i, attempt=1))
    previous = 32
    for turn, cap in enumerate((64, 64, 512)):
        hits = len(prompts[0])
        prompts = [p + [p[0]] * previous + [1] * 32 for p in prompts]
        stream(d, f"turn-{turn}", 1300 + turn, prompts, cap, hits)
        previous = cap
    save(d / "complete.json", dict(order=d.name, profile="chats", recalls=records))

    def decode(ids):
        return audit.CODES[ids[0]]

    assert audit.long_order(d, "chats", "selected", decode)["retries"] == 0
    prompts[0][-33] = 2
    stream(d, "turn-2", 1302, prompts, 512, hits)
    with pytest.raises(audit.Invalid, match="continuation"):
        audit.long_order(d, "chats", "selected", decode)


def test_shared_cache_hits(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "BASE", 64)
    d = tmp_path / "reverse"
    sample(d)
    prefix = [2] * 64
    stream(d, "producer", 1400, [prefix + [1] * 512], 32, 0)
    records = [dict(phase="producer", index=2, attempt=1)]
    for n in (1, 4):
        for repeat in range(3):
            phase = f"read-{n}-{repeat}"
            prompts = [prefix + [100 * n + 10 * repeat + i] * 32 for i in range(n)]
            stream(d, phase, 1500 + repeat, prompts, 256, 64)
            records.extend(dict(phase=f"{phase}-r{i}", index=2, attempt=1) for i in range(n))
    save(d / "complete.json", dict(order=d.name, profile="shared", recalls=records))

    def decode(ids):
        return audit.CODES[2]

    result = audit.long_order(d, "shared", "selected", decode)
    assert result["metrics"]["read-4"]["ttft_s"]["count"] == 12
    stream(d, phase, 1500 + repeat, prompts, 256, 32)
    with pytest.raises(audit.Invalid, match="Shared"):
        audit.long_order(d, "shared", "selected", decode)
