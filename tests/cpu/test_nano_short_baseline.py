from types import SimpleNamespace

import pytest

from scripts import nano_short_baseline as baseline


def trial(duration, **change):
    row = dict(length=64, finish="length", ttft=0.25, last_token_time=0.25 + duration, elapsed=20)
    return {**row, **change}


def test_last_delivery_and_unpooled_rate():
    rows = [trial(duration) for duration in (3, 1, 7)]
    assert baseline.summarize(rows) == dict(minimum=9, median=21, maximum=63)
    with pytest.raises(ValueError):
        baseline.summarize(rows + rows)


@pytest.mark.parametrize(
    "change",
    [
        {"finish": "stop"},
        {"length": 63},
        {"length": 64.0},
        {"ttft": True},
        {"ttft": 0},
        {"ttft": 1.25},
        {"elapsed": 1},
        {"elapsed": float("inf")},
        {"last_token_time": float("nan")},
    ],
)
def test_bad_delivery(change):
    with pytest.raises(ValueError):
        baseline.rate(trial(1, **change))


@pytest.mark.parametrize("case", ("code", "english"))
def test_locked_raw_fixture(case):
    ids = baseline.nf.CASES[case][1].copy()
    info = dict(prompt_length=len(ids), prompt_digest=baseline.PROMPTS[case], cap=64, ignore_eos=False)
    runner = SimpleNamespace(workload_prompt=lambda key: (ids, info))
    assert baseline.fixture(runner, case) == ids
    info["ignore_eos"] = True
    with pytest.raises(ValueError):
        baseline.fixture(runner, case)
    info["ignore_eos"] = False
    ids[1] += 1
    with pytest.raises(ValueError):
        baseline.fixture(runner, case)


@pytest.mark.parametrize("warmup", (True, False))
@pytest.mark.parametrize("candidate", (True, False))
@pytest.mark.parametrize("n", (6, 7))
@pytest.mark.parametrize("startup", (0, 1))
def test_exact_replays(warmup, candidate, n, startup):
    # The installed engine can warm a stream and invalidate it before capture.
    # This leaves one extra warm-up through both control and timed requests.
    start = (2 + startup, 2, 70)
    before = dict(fusion=start, router=start)
    extra = n if candidate and not warmup else 0
    step = 62 if warmup else 63
    end = (3 + startup, 3, 132) if warmup else (2 + startup, 2, 133 + extra)
    after = dict(fusion=end, router=end)
    if candidate:
        before["short"] = (*start, 1, 6)
        after["short"] = (*end, 1 if warmup else 2, 6 + extra)

    def check(receipt):
        return baseline.check_replays(before, receipt, prompt_length=n, warmup=warmup, candidate=candidate)

    assert check(after) == (step + extra, step)
    for name, counters in after.items():
        for i in range(len(counters)):
            corrupted = list(counters)
            corrupted[i] += 1
            with pytest.raises(ValueError):
                check({**after, name: corrupted})
        with pytest.raises(ValueError):
            check({k: v for k, v in after.items() if k != name})


def set_native(monkeypatch):
    for key in list(baseline.os.environ):
        if key.startswith("VLLM_CDNA2_"):
            monkeypatch.delenv(key)
    for key, value in baseline.NATIVE_ENV.items():
        monkeypatch.setenv(key, value)


def test_native_worker_only(monkeypatch):
    set_native(monkeypatch)
    options = baseline.native_settings("model")
    assert options["speculative_config"] == dict(method="cdna2_nano_mtp", num_speculative_tokens=1)
    assert options["tensor_parallel_size"] == options["pipeline_parallel_size"] == 1
    assert options["max_num_seqs"] == 2 and not options["enable_prefix_caching"]
    assert options["max_model_len"] == 4096 and options["max_num_batched_tokens"] == 512
    assert options["dtype"] == "bfloat16" and options["enforce_eager"]
    for key in baseline.NATIVE_ENV:
        with monkeypatch.context() as patch:
            patch.delenv(key)
            with pytest.raises(ValueError, match="native Nano profile"):
                baseline.native_settings("model")


@pytest.mark.parametrize(
    "flag,value",
    [
        ("4K", "0"),
        ("MTP_DEPTH", "2"),
        ("INDEX", "tiled"),
        ("MTP_BATCH_GDP", "0"),
        ("MTP_GRAPH", "0"),
        ("GRAPH_4K", "1"),
        ("PREFILL_4K", "1"),
        ("SHORT_GRAPH", "1"),
        ("CONV_SILU", "1"),
        ("GATED_RMS", "1"),
        ("FUSED_ROUTER", "1"),
        ("VOCAB_HEAD", "cached_fp32"),
        ("LONG_CONTEXT", "1"),
        ("C4_EAGER", "1"),
    ],
)
def test_native_rejects_mixed_profile(monkeypatch, flag, value):
    set_native(monkeypatch)
    monkeypatch.setenv("VLLM_CDNA2_NANO_" + flag, value)
    with pytest.raises(ValueError, match="native Nano profile"):
        baseline.native_settings("model")
