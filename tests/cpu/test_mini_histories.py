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


def test_missing_sampled_recall_retries_same_prompt(monkeypatch):
    calls = []
    first = dict(output_token_ids=[1])
    second = dict(output_token_ids=[2])

    def cohort(directory, start, phase, items, seed, *, hits):
        calls.append((phase, items, seed, hits))
        return [second], {}

    def recall(row, index):
        if row is first:
            raise study.RecallMiss("Failed retrieval")

    monkeypatch.setattr(study, "recall", recall)
    monkeypatch.setattr(study.live, "cohort", cohort)
    prompt = [0] * study.BASE + [1] * 32
    passed, record = study.checked_recall(None, None, "branch", 1500, 2, first, prompt, 256)
    assert passed is second
    assert record == dict(phase="branch", index=2, attempt=2)
    assert len(calls) == 1 and calls[0][:3] == ("branch-recall-1", [study.item(prompt, 256)], 11500)
    assert callable(calls[0][3])


def test_foreign_code_is_never_retried(monkeypatch):
    monkeypatch.setattr(study.live, "cohort", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError()))
    monkeypatch.setattr(study.serve, "call", lambda *args: dict(prompt=study.CODES[0] + " " + study.CODES[1]))
    with pytest.raises(ValueError, match="conversation"):
        study.checked_recall(
            None, None, "branch", 1500, 0, dict(output_token_ids=[1, 2]), [0] * study.BASE, 256
        )


def test_missing_recall_exhausts_bounded_attempts(monkeypatch):
    calls = []
    monkeypatch.setattr(study, "recall", lambda *args: (_ for _ in ()).throw(study.RecallMiss("no code")))

    def cohort(directory, start, phase, items, seed, *, hits):
        calls.append(phase)
        return [dict(output_token_ids=[len(calls)])], {}

    monkeypatch.setattr(study.live, "cohort", cohort)
    with pytest.raises(study.RecallMiss):
        study.checked_recall(None, None, "branch", 1500, 0, dict(output_token_ids=[0]), [0] * study.BASE, 256)
    assert len(calls) == study.RECALL_ATTEMPTS - 1


@pytest.mark.parametrize(
    ("length", "minimum", "valid", "invalid"),
    [
        (study.BASE, study.BASE - 32, (study.BASE - 32,), (0, study.BASE - 64, study.BASE, study.BASE - 31)),
        (study.BASE + 32, study.BASE, (study.BASE,), (study.BASE - 32, study.BASE + 32, study.BASE + 31)),
        (
            study.BASE + 512,
            study.BASE,
            (study.BASE, study.BASE + 448, study.BASE + 480),
            (study.BASE - 32, study.BASE + 512, study.BASE + 481),
        ),
    ],
)
def test_retry_prefix_accepts_only_legal_cached_blocks(length, minimum, valid, invalid):
    prompt = [0] * length
    row = dict(prompt_token_ids=prompt, cached_tokens=valid[0])
    for count in valid:
        row["cached_tokens"] = count
        assert study.retry_prefix([row], minimum=minimum) == {study.digest(prompt): count}
    for count in invalid:
        row["cached_tokens"] = count
        with pytest.raises(ValueError, match="prefix"):
            study.retry_prefix([row], minimum=minimum)


def test_cold_recall_retry_accepts_full_blocks_below_prompt(monkeypatch):
    calls = []
    first = dict(output_token_ids=[1])
    second = dict(output_token_ids=[2])

    def cohort(directory, start, phase, items, seed, *, hits):
        calls.append((phase, items, seed, hits))
        return [second], {}

    def recall(row, index):
        if row is first:
            raise study.RecallMiss("Failed retrieval")

    monkeypatch.setattr(study, "recall", recall)
    monkeypatch.setattr(study.live, "cohort", cohort)
    prompt = [0] * study.BASE
    passed, record = study.checked_recall(None, None, "cold-0", 1200, 0, first, prompt, 32)
    assert passed is second and record["attempt"] == 2
    hits = calls[0][3]
    assert hits([dict(prompt_token_ids=prompt, cached_tokens=study.BASE - 32)]) == {
        study.digest(prompt): study.BASE - 32
    }
