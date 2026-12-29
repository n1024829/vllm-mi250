from types import SimpleNamespace

import pytest

from scripts.nano_tp2_eager import check_ranks, replay, settings
from vllm_cdna2.models.mistral5_nano.nano_full import CASES

ENV = dict(
    SLURM_JOB_ID="23",
    SLURM_JOB_PARTITION="MI210",
    SLURM_JOB_NUM_NODES="1",
    SLURM_GPUS_ON_NODE="2",
    SLURM_JOB_GPUS="0,1",
    ROCR_VISIBLE_DEVICES="0,1",
    VLLM_CDNA2_ENABLE="1",
    VLLM_CDNA2_NANO="1",
    VLLM_PLUGINS="vllm_cdna2",
    HF_HUB_OFFLINE="1",
    VLLM_WORKER_MULTIPROC_METHOD="spawn",
)


def test_only_eager_tp2():
    opts = settings(ENV)
    assert opts["tensor_parallel_size"] == 2 and opts["distributed_executor_backend"] == "mp"
    assert opts["enforce_eager"] and opts["max_num_seqs"] == 1 and not opts["enable_prefix_caching"]
    assert "speculative_config" not in opts
    assert opts["worker_extension_cls"] == "scripts.nano_tp2_eager.NanoProbe"
    assert not opts["enable_extensible_kv_cache"]
    for key in (*ENV, "VLLM_CDNA2_NANO_4K", "VLLM_CDNA2_NANO_GRAPH_4K", "HIP_VISIBLE_DEVICES"):
        with pytest.raises(RuntimeError):
            settings(ENV | {key: ""})


def test_two_matching_banks():
    left, right = (0, 3, b"a"), (1, 3, b"b")
    expected = [left, right]
    check_ranks([list(right), list(left)], expected)
    for records in ([left], [right, right], [left, (1, 2, b"b")], [left, (1, 3, b"a")]):
        with pytest.raises(ValueError):
            check_ranks(records, expected)
    with pytest.raises(ValueError):
        check_ranks([(0, 3, b"b"), (1, 3, b"a")], expected)


@pytest.mark.parametrize("fault", [None, "score", "token", "stop"])
def test_reverse_replay_stops_at_first_drift(fault):
    calls = []
    baseline = {name: dict(tokens=[2], scores=[-0.5], finish="stop") for name in CASES}

    def generate(requests, params, use_tqdm):
        ids = requests[0]["prompt_token_ids"]
        calls.append(ids)
        fail = fault if len(calls) == 6 else None
        token = 3 if fail == "token" else 2
        out = SimpleNamespace(
            token_ids=[token],
            finish_reason="length" if fail == "stop" else "stop",
            logprobs=[{token: SimpleNamespace(logprob=-0.61 if fail == "score" else -0.5)}],
        )
        return [SimpleNamespace(finished=True, prompt_token_ids=ids, outputs=[out])]

    llm = SimpleNamespace(generate=generate)
    if fault:
        with pytest.raises(ValueError, match="mismatch on .* pass 2") as exc:
            replay(llm, None, baseline)
        if fault == "score":
            assert "step 1, absolute error 0.11" in str(exc.value)
        assert len(calls) == 6
    else:
        assert replay(llm, None, baseline) == [0, 0]
        expected = [ids for _, ids in CASES.values()]
        assert calls == expected + expected[::-1]


def test_mtp_depth_and_rank_consensus():
    from scripts.nano_tp2_eager import matching_trace

    opts = settings(ENV, 1)
    assert opts["speculative_config"] == dict(method="cdna2_nano_mtp", num_speculative_tokens=1)
    assert opts["tensor_parallel_size"] == 2
    for depth in (-1, 2, 3, 4, True):
        with pytest.raises(ValueError):
            settings(ENV, depth)
    assert matching_trace([(1, ["a"]), (0, ["a"])]) == ["a"]
    for rows in ([(0, []), (1, [])], [(0, [1]), (0, [1])], [(1, [1]), (0, [2])]):
        with pytest.raises(ValueError):
            matching_trace(rows)


def test_partial_acceptance_omits_censored_last_window_per_request():
    from scripts.nano_tp2_eager import acceptance

    partial = dict(width=4, committed=2, resumed_after_rejection=True)
    full = dict(width=4, committed=4, resumed_after_rejection=False)
    assert acceptance([[partial, full], [full, partial]], 3) == dict(accepted=4, proposed=6, acceptance=4 / 6)
    for windows in ([[partial]], [[full, partial]], [[dict(partial, committed=1), full]]):
        with pytest.raises(ValueError):
            acceptance(windows, 3)


def test_tp2_benchmark_checks_warmups_and_separates_events(monkeypatch):
    from scripts import nano_tp2_eager as eager

    expected = {name: dict(tokens=[3] * 64, scores=[-0.1] * 64, finish="length") for name in CASES}
    calls = []

    def generate(engine, ids, tag, params, *, cap):
        calls.append(tag)
        assert cap == 64
        return expected["code"] | dict(ttft=0.5, decode_tps=5.0, elapsed=13.1)

    def apply(fn):
        calls.append(fn)
        return [dict(rank=i, calls=28) for i in range(2)]

    llm = SimpleNamespace(llm_engine=object(), collective_rpc=apply)
    monkeypatch.setattr(eager.nf, "generate", generate)
    result = eager.benchmark(llm, None, expected)
    assert len(result["scored"]) == 4
    assert result["scored"]["code-english-code"]["prompt_tps"]["median"] == 14
    assert calls[-4:] == ["nano_memory", "nano_start_collectives", "collectives", "nano_finish_collectives"]
    assert len(calls) == 18
    calls.clear()
    with pytest.raises(ValueError, match="Greedy mismatch"):
        eager.benchmark(llm, None, expected | {"english": expected["english"] | dict(tokens=[4] * 64)})
    assert calls == ["warm-english"]
    pair = {"code": [1, 2], "edit": [1, 2, 3]}
    results = eager.benchmark(llm, None, expected | {"edit": expected["code"]}, prompts=pair)
    assert results["scored"]["edit-code-edit"]["elapsed"]["median"] == 13.1
    with pytest.raises(ValueError, match="two short prompts"):
        eager.benchmark(llm, None, expected, prompts=pair | {"edit": [1] * 65})


def test_ordered_rpc_requires_both_dispatch_settings(monkeypatch):
    from scripts import nano_tp2_eager as eager

    bank = SimpleNamespace(ordered=object(), serial_projections=True)
    probe = SimpleNamespace(get_model=lambda: SimpleNamespace(model=bank))
    monkeypatch.setattr(eager, "rank_evidence", lambda target: target.model)
    assert eager.NanoProbe.nano_rank_evidence(probe, True) is bank
    for ordered, serial in [(None, True), (object(), False), (None, False)]:
        bank.ordered, bank.serial_projections = ordered, serial
        with pytest.raises(ValueError, match="Wrong TP2 arithmetic"):
            eager.NanoProbe.nano_rank_evidence(probe, True)
    assert eager.NanoProbe.nano_rank_evidence(probe) is bank


@pytest.mark.parametrize("fail", [False, True])
def test_engine_shutdown_on_success_and_score_failure(fail):
    from contextlib import nullcontext

    from scripts.nano_tp2_eager import managed_engine

    calls = []
    core = SimpleNamespace(shutdown=lambda *, timeout: calls.append(timeout))
    llm = SimpleNamespace(llm_engine=SimpleNamespace(engine_core=core))
    with pytest.raises(ValueError, match="drift") if fail else nullcontext():
        with managed_engine(lambda: llm, {}) as engine:
            assert engine is llm and not calls
            if fail:
                raise ValueError("drift")
    assert calls == [60]


def test_tp2_verification_checks_both_ranks_and_all_layers():
    from scripts.nano_tp2_eager import check_windows

    assert check_windows([(1, 96), (0, 96)], True) == 3
    assert check_windows([(0, 0), (1, 0)], False) == 0
    for bad in [[(0, 32)], [(0, 32), (0, 32)], [(0, 32), (1, 64)], [(0, 31), (1, 31)], [(0, 0), (1, 0)]]:
        with pytest.raises(ValueError):
            check_windows(bad, True)
    with pytest.raises(ValueError):
        check_windows([(0, 32), (1, 32)], False)


@pytest.mark.parametrize("missing", ["--benchmark", "--ordered", "--row-w2", "digest", None])
def test_holdout_requires_qualified_tp2_before_loading(monkeypatch, missing):
    from scripts import nano_tp2_eager as eager

    flags = ["--benchmark", "--ordered", "--row-w2"]
    argv = ["probe", "identity", "receipt", "--holdout", "held", *(f for f in flags if f != missing)]
    monkeypatch.setattr("sys.argv", argv)
    monkeypatch.setattr(eager.os, "environ", ENV.copy())
    digest = "5b0e5027cd8f71a5ca00cfd69c5475d316c4c695d811b2b0fe33f747e90bb5f3"

    def checksum(path):
        if path.name == "held":
            return "bad" if missing == "digest" else digest
        return "receipt"

    class ReadyToLoad(Exception):
        pass

    def stop(model):
        assert eager.os.environ["VLLM_CDNA2_NANO_TP2_ROW_W2"] == "1"
        assert eager.os.environ["VLLM_CDNA2_NANO_TP2_ORDERED"] == "1"
        raise ReadyToLoad

    monkeypatch.setattr(eager, "sha", checksum)
    monkeypatch.setattr(eager, "read", lambda path: {})
    monkeypatch.setattr(eager.q, "check_mount", stop)
    if missing:
        with pytest.raises(ValueError, match="Holdout requires"):
            eager.main()
    else:
        with pytest.raises(ReadyToLoad):
            eager.main()


def test_phase_events_are_separate_and_hooks_restored():
    from scripts.nano_tp2_eager import phase_probe, phase_report

    class Event:
        def __init__(self, *, enable_timing):
            assert enable_timing
            self.recorded = False

        def record(self):
            self.recorded = True

        def elapsed_time(self, other):
            assert other is not self and self.recorded and other.recorded
            return 0.25

    class Tensor:
        def __len__(self):
            return 10

        def numel(self):
            return 20

        def element_size(self):
            return 2

    def execute(tensor, *, dim=None):
        assert dim in (None, -1)
        return tensor

    dist = SimpleNamespace(tensor_model_parallel_all_gather=execute)
    ops = SimpleNamespace(wide_read=execute, wide_write=execute)
    bank = SimpleNamespace(tp=2, row_w2=True, ordered=ops)
    target = SimpleNamespace(model=bank, reduce=execute)
    stack, events = phase_probe(target, dist, SimpleNamespace(Event=Event))
    x = Tensor()
    with pytest.raises(InterruptedError), stack:
        assert dist.tensor_model_parallel_all_gather(x, dim=-1) is x
        assert target.reduce(x) is ops.wide_read(x) is ops.wide_write(x) is x
        raise InterruptedError
    assert (
        target.reduce is ops.wide_write is ops.wide_read is dist.tensor_model_parallel_all_gather is execute
    )
    report = phase_report(1, events)
    assert report["rank"] == 1
    assert report["phases"] == dict.fromkeys(
        ("gather", "reduce", "read", "write"), dict(calls=1, rows=10, input_bytes=40, ms=0.25)
    )


@pytest.mark.parametrize("prompt,expert_calls", [(6, 1932), (26, 1792)])
def test_both_ranks_require_complete_phase_evidence(prompt, expert_calls):
    from copy import deepcopy

    from scripts.nano_tp2_eager import check_phases

    phases = {}
    for key, calls, rows, size in [
        ("gather", expert_calls, 280, 4096),
        ("reduce", expert_calls, 28, 30720),
        ("read", 6464, 101, 18432),
        ("write", 4608, 72, 18432),
    ]:
        count = rows * (prompt + 63)
        phases[key] = dict(calls=calls, rows=count, input_bytes=size * count, ms=1.0)
    ranks = [dict(rank=i, phases=deepcopy(phases)) for i in range(2)]
    check_phases(ranks, prompt, 64)
    with pytest.raises(ValueError):
        check_phases(ranks[:1], prompt, 64)
    for name in phases:
        for key, bad in (("calls", 1), ("rows", 0), ("ms", float("nan")), ("input_bytes", 1)):
            broken = deepcopy(ranks)
            broken[1]["phases"][name][key] = bad
            with pytest.raises(ValueError):
                check_phases(broken, prompt, 64)
    for key in phases:
        broken = deepcopy(ranks)
        for rank in broken:
            rank["phases"][key]["input_bytes"] //= 2
        with pytest.raises(ValueError):
            check_phases(broken, prompt, 64)
    del ranks[1]["phases"]["read"]
    with pytest.raises(ValueError, match="inventory"):
        check_phases(ranks, prompt, 64)
