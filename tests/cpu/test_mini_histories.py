import pytest

from scripts import mini_histories as study


@pytest.fixture
def calls(monkeypatch):
    records = []
    monkeypatch.setattr(
        study.serve, "prompt_tokens", lambda text: [ord(word[0]) for word in text.split()] or [32]
    )
    monkeypatch.setattr(study, "recall", lambda *args: None)

    def cohort(directory, start, phase, items, seed, *, hits, **kwargs):
        if callable(hits):
            hits = hits.args[0]
        records.append((phase, items, hits))
        rows = [
            dict(output_token_ids=[i + 1] * x["max_tokens"], cached_tokens=hits) for i, x in enumerate(items)
        ]
        proof = dict(
            aggregate_tps=45,
            requests=[dict(ttft=1, elapsed=3, decode_tps=18, finish="length") for _ in items],
        )
        return rows, proof

    monkeypatch.setattr(study.live, "cohort", cohort)
    return records


def test_histories_retain_actual_replies(calls):
    study.independent(None, None, False)
    assert [x[2] for x in calls] == [0, 0, 262144, 262208, 262304]
    assert calls[0][1][0]["input_ids"][:32] != calls[1][1][0]["input_ids"][:32]
    last = calls[-1][1]
    for i, row in enumerate(last):
        assert row["input_ids"][-96:-32] == [i + 1] * 64
        assert len(row["input_ids"]) + row["max_tokens"] + 16 == study.SHARED_WINDOW
    with pytest.raises(ValueError, match="headroom"):
        study.item(last[0]["input_ids"], 513)


def test_shared_producer_and_reversed_readers(calls):
    summary = study.shared(None, None, True)
    assert [len(x[1]) for x in calls] == [1, 4, 4, 4, 1, 1, 1]
    producer = calls[0][1][0]["input_ids"]
    assert len(producer) == 262144 + 512
    assert summary["4"]["requests"] == 12
    for _, items, hits in calls[1:]:
        assert hits == 262144 and all(r["input_ids"][:-32] == producer[:-512] for r in items)


def test_extensions_match_each_reader():
    rows = [dict(prompt_token_ids=[i] * 160, cached_tokens=n) for i, n in enumerate([96, 128])]
    assert sorted(study.extension(96, rows).values()) == [96, 128]
    for invalid in (64, 97, 160):
        rows[1]["cached_tokens"] = invalid
        with pytest.raises(ValueError, match="Lost"):
            study.extension(96, rows)


def test_isolation_and_cli(monkeypatch):
    row = dict(output_token_ids=[1, 2])
    monkeypatch.setattr(study.serve, "call", lambda *args: dict(prompt=study.CODES[0] + " " + study.CODES[1]))
    with pytest.raises(ValueError, match="conversation"):
        study.recall(row, 0)
    for config in study.PROFILES.values():
        cmd = study.live.command("probabilistic", config)
        assert cmd[cmd.index("--config") + 1] == f"configs/{config}.yaml"
        with pytest.raises(ValueError):
            study.live.command("greedy", config)
