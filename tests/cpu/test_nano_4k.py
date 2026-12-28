from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from vllm_cdna2.io import digest, read, save, sha
from vllm_cdna2.models.mistral5_nano import qualification as q
from vllm_cdna2.models.mistral5_nano import rollback, run_4k
from vllm_cdna2.models.mistral5_nano.layout import layers

ARCHIVE = Path(__file__).parents[2] / "docs/research/2026-12-19-mi210-records/nano.json"


def test_long_oracle_requires_original_and_full_coverage():
    archive = read(ARCHIVE)
    baseline = archive["cpu"]
    expected = deepcopy(baseline)
    for row in expected.values():
        row["scores"] += [-1.0] * 56
        row["tokens"] += [1000] * 56
    data = dict(
        plan=q.PLAN_SHA256,
        original=q.ORIGINAL,
        revision=archive["revision"],
        prompts=digest(q.CASES),
        torch="2.13.0+rocm10.1.0",
        cap=64,
        device_execution=False,
        source=sha(q.reference_4k.__file__),
        cases=expected,
        prefix_errors={k: 0 for k in expected},
    )
    assert q.check_reference(baseline, data, archive) == expected
    assert not any(q.archive_comparison(archive, expected).values())
    for key, value in (("original", "other"), ("source", "changed"), ("cap", 8), ("device_execution", True)):
        with pytest.raises(ValueError):
            q.check_reference(baseline, {**data, key: value}, archive)
    for idx, value in ((7, -100.0), (63, float("nan"))):
        bad = deepcopy(data)
        bad["cases"]["code"]["scores"][idx] = value
        with pytest.raises(ValueError):
            q.check_reference(baseline, bad, archive)
    with pytest.raises(ValueError):
        q.nf.compare(expected, expected)


def test_trace_receipts_are_separate_and_immutable(tmp_path):
    from vllm_cdna2.io import save, sha

    serial, _ = fixture()
    report = dict(
        stage="complete",
        arm="target-1",
        identity="snapshot",
        passes=[dict(digest="same")] * 2,
        settings=q.settings("/models", 0),
        traces={},
    )
    for name in q.CASES:
        path = tmp_path / f"states-{name}.json"
        save(path, serial)
        report["traces"][name] = sha(path)
        save(tmp_path / f"trace-{name}.json", dict(tokens=[1]))
    save(tmp_path / "result.json", report)
    assert rollback.controls(tmp_path, "snapshot")["english"] == serial
    save(tmp_path / "states-json.json", [])
    with pytest.raises(ValueError, match="Changed"):
        rollback.controls(tmp_path, "snapshot")


def test_worker_handles_overlap_abort_and_recovery(monkeypatch):
    from vllm_cdna2.models.mistral5_nano import qualification_worker as worker

    expected = read(ARCHIVE)["cpu"]
    pending = {}

    class Engine:
        def add_request(self, tag, prompt, params):
            pending[tag] = prompt["prompt_token_ids"]

        def has_unfinished_requests(self):
            return bool(pending)

        def abort_request(self, ids):
            for request in ids:
                del pending[request]

        def step(self):
            results = []
            for request, ids in list(pending.items()):
                case = next(k for k, v in q.CASES.items() if ids == v[1])
                row = expected[case]
                finish = not request.endswith("-abort")
                if finish:
                    del pending[request]
                tokens = row["tokens"][: 8 if finish else 1]
                probs = [{t: NS(logprob=s)} for t, s in zip(tokens, row["scores"])]
                out = NS(token_ids=tokens, logprobs=probs, finish_reason="length" if finish else None)
                results.append(NS(request_id=request, prompt_token_ids=ids, finished=finish, outputs=[out]))
            return results

    monkeypatch.setattr(worker, "sampling", lambda cap, **kw: cap)
    summary = worker.concurrent(Engine(), expected, "test")
    assert summary["overlap"] and summary["recovered"] and not pending


def test_diagnostic_stops_at_first_bad_decision():
    ref = dict(tokens=[1, 5, 6], scores=[-1.0, -2.0, -3.0], finish="length")
    assert q.first_difference(ref, ref) is None
    bad = dict(tokens=[1, 5, 9], scores=[-1.0, -2.11, -3.0], finish="stop")
    assert q.first_difference(bad, ref)["decision"] == 2
    bad["scores"] = ref["scores"]
    assert q.first_difference(bad, ref)["field"] == "id"
    bad["tokens"] = ref["tokens"]
    assert q.first_difference(bad, ref)["field"] == "stop"


def test_4k_contract():
    assert len(q.boundaries()) + 8 == 4096 and q.boundaries()[0] == 1
    opts = q.settings("/models", 0)
    assert opts["enforce_eager"] and not opts["enable_prefix_caching"]
    assert opts["max_model_len"] == 4096 and opts["max_num_seqs"] == 2
    assert "speculative_config" not in opts
    assert q.settings("/models", 1)["speculative_config"]["num_speculative_tokens"] == 1
    for depth in (True, -1, 2, 3):
        with pytest.raises(ValueError):
            q.settings("/models", depth)


def test_kit_mutation_rejected_before_install_check(tmp_path, monkeypatch):
    wheel = "vllm_cdna2-1-py3-none-any.whl"
    names = (wheel, "nano-plan.json", "original.json", "reference.json", "nano-4k.sh", "nano-4k.yaml")
    for name in names:
        (tmp_path / name).write_bytes(b"locked")
    manifest = dict(
        runtime=run_4k.runtime.runtime()["stock_image"],
        wheel=wheel,
        files={n: sha(tmp_path / n) for n in names},
    )
    path = tmp_path / "manifest.json"
    save(path, manifest)
    checksum = sha(path)
    checked = []
    monkeypatch.setattr(run_4k, "verify_wheel", checked.append)
    run_4k.verify(tmp_path, checksum)
    with pytest.raises(ValueError, match="checksum"):
        run_4k.verify(tmp_path, "0" * 64)
    for name in names:
        (tmp_path / name).write_bytes(b"changed")
        with pytest.raises(ValueError, match="Changed kit"):
            run_4k.verify(tmp_path, checksum)
        (tmp_path / name).write_bytes(b"locked")
    assert checked == [tmp_path / wheel]


def test_mixed_context_keeps_real_request_limits(monkeypatch):
    from vllm_cdna2.models.mistral5_nano import qualification_worker as worker

    prompts = {"english": q.CASES["english"][1], "boundary": q.boundaries()}
    expected = {
        k: dict(tokens=[7] * n, finish="length", scores=[-1.0] * n)
        for k, n in (("english", 64), ("boundary", 8))
    }
    requests = []
    monkeypatch.setattr(worker, "sampling", lambda n, ignore_eos: (n, ignore_eos))

    def add(request, prompt, params):
        requests.append((request, len(prompt["prompt_token_ids"]), params))

    def item(name, count, finished):
        out = NS(token_ids=[7] * count, logprobs=[{7: NS(logprob=-1.0)}] * count, finish_reason="length")
        return NS(request_id="test-" + name, prompt_token_ids=prompts[name], outputs=[out], finished=finished)

    steps = [
        [item("english", 1, False)],
        [item("english", 12, False), item("boundary", 8, True)],
        [item("english", 64, True)],
    ]
    engine = NS(add_request=add, has_unfinished_requests=lambda: bool(steps), step=lambda: steps.pop(0))
    assert worker.simultaneous(engine, prompts, expected, "test", limit_case="boundary") == expected
    assert requests == [("test-english", 6, (64, False)), ("test-boundary", 4088, (8, True))]
    steps.extend([[item("english", 64, True)], [item("boundary", 8, True)]])
    with pytest.raises(ValueError, match="overlapping"):
        worker.simultaneous(engine, prompts, expected, "test", limit_case="boundary")


def successful(arm, remaining):
    assert 0 < remaining <= 5100
    if arm in ("verify", "http"):
        return dict(stage="complete")
    trials = {
        name: [
            dict(
                digest=name,
                finish="length",
                length=64,
                ttft=1.0,
                decode_tps=10 + j,
                elapsed=5 + j + int(arm.startswith("target")),
            )
            for j in range(3)
        ]
        for name in q.TIMED
    }
    return dict(
        arm=arm,
        stage="complete",
        boundary="4k",
        passes=[dict(digest="same")] * 2,
        rollback=dict(accepted=2),
        trials=trials,
    )


@pytest.mark.parametrize("focus", [*q.ARMS, "http"])
def test_diagnostic_rerun_needs_new_controls_and_is_never_qualified(tmp_path, focus):
    result = run_4k.schedule(successful, tmp_path, 2400, lambda: 0, focus=focus)
    expected = ["verify", "target-1"] + ([] if focus == "target-1" else [focus])
    assert result["order"] == expected
    assert result["status"] == "diagnostic" and result["diagnostic_passed"]
    assert result["target_checks"] == "pending" and not result["production_enabled"]


def test_session_must_stop_on_changed_inputs(monkeypatch):
    monkeypatch.setattr(q, "inputs", lambda *a, **kw: ("original", "expected", "new"))
    with pytest.raises(RuntimeError, match="Changed qualification"):
        q.worker_inputs(None, None, "old")
    assert q.worker_inputs(None, None, "new") == ("original", "expected")

    def invalid(*args, **kwargs):
        raise ValueError("reference changed")

    monkeypatch.setattr(q, "inputs", invalid)
    with pytest.raises(RuntimeError, match="Invalid qualification"):
        q.worker_inputs(None, None, "new")


def test_session_must_stop_on_wrong_device_or_compiler(monkeypatch):
    from vllm_cdna2.models.mistral5_nano import qualification_worker as worker

    monkeypatch.setattr(worker, "version", lambda _: worker.runtime.rocm_build())
    cuda = NS(device_count=lambda: 1, get_device_properties=lambda _: NS(gcnArchName="gfx942"))
    torch = NS(cuda=cuda, version=NS(hip=True), __version__="2.13.0+rocm10.1.0")
    with pytest.raises(RuntimeError, match="Invalid qualification environment"):
        worker.check_environment(torch)

    def wrong_compiler():
        raise ValueError("wrong compiler")

    cuda.get_device_properties = lambda _: NS(gcnArchName="gfx90a")
    monkeypatch.setattr(worker, "check_triton", wrong_compiler)
    with pytest.raises(RuntimeError, match="Invalid qualification environment"):
        worker.check_environment(torch)


def test_two_orders_and_spreads(tmp_path):
    result = run_4k.schedule(successful, tmp_path, 5100, lambda: 0)
    assert result["status"] == "complete" and not result["production_enabled"]
    assert result["order"] == ["verify", "target-1", "http", "mtp-1", "mtp-2", "target-2"]
    assert result["mtp_faster_in_both_orders"]
    assert result["orders"][1]["cases"]["code"]["mtp-2"]["elapsed"] == dict(minimum=5, maximum=7, median=6)
    reports = {a: successful(a, 5100) for a in q.ARMS}
    reports["mtp-1"]["trials"]["code"][0]["digest"] = "different"
    with pytest.raises(ValueError, match="Unmatched"):
        q.paired(reports)


@pytest.mark.parametrize("bad", ["verify", "target-1", "http", "mtp-1", "mtp-2", "target-2"])
def test_no_dependent_work_on_failure(bad, tmp_path):
    called = []

    def launch(name, remaining):
        called.append(name)
        row = successful(name, remaining)
        if name == bad:
            row.update(stage="failed")
        return row

    with pytest.raises(ValueError):
        run_4k.schedule(launch, tmp_path, 5100, lambda: 0)
    assert called[-1] == bad and read(tmp_path / "status.json")["status"] == "stopped"


@pytest.mark.parametrize("overhead,paired", [(0, True), (1, True), (150, True), (1500, False)])
def test_paid_clock_reserves_http_and_second_target(tmp_path, overhead, paired):
    now = [overhead]
    durations = {"verify": 5, "target-1": 20, "http": 12, "mtp-1": 14, "mtp-2": 14, "target-2": 16}

    def launch(name, remaining):
        seconds = durations[name] * 60
        assert remaining >= seconds
        now[0] += seconds
        return successful(name, remaining)

    status = run_4k.schedule(launch, tmp_path, 5100, lambda: now[0])
    assert status["target_checks"] == status["http"] == "passed"
    assert ("orders" in status) == paired
    assert status["status"] == ("complete" if paired else "incomplete")
    assert now[0] <= 5100


@pytest.mark.parametrize("failure", ["rejected", "timeout"])
def test_optional_mtp_has_no_second_attempt(tmp_path, failure):
    import subprocess

    now = [0]

    def launch(name, remaining):
        if name == "mtp-1":
            if failure == "timeout":
                now[0] += remaining + 20
                raise subprocess.TimeoutExpired(name, remaining)
            return dict(stage="rejected", failure="rollback drift")
        return successful(name, remaining)

    status = run_4k.schedule(launch, tmp_path, 5100, lambda: now[0])
    assert status["order"] == ["verify", "target-1", "http", "target-2"]
    assert status["status"] == "incomplete" and status["target_checks"] == "passed"
    assert "orders" not in status and "mtp_failure" in status


def test_no_4k_credit_for_different_restarts(tmp_path):
    def launch(name, remaining):
        row = successful(name, remaining)
        if name == "target-2":
            row["boundary"] = "different"
        return row

    with pytest.raises(ValueError, match="4K drift"):
        run_4k.schedule(launch, tmp_path, 5100, lambda: 0)
    assert read(tmp_path / "status.json")["status"] == "stopped"


def test_tokenizer_only_sees_two_verified_files(tmp_path):
    folder = tmp_path / "tokenizer"
    folder.mkdir()
    for name in ("config.json", "tekken.json"):
        (tmp_path / name).write_bytes(b"test")
        (folder / name).write_bytes(b"test")
    q.check_mount(folder, folder)
    with pytest.raises(ValueError, match="mount"):
        q.check_mount(tmp_path, folder)
    (folder / "params.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="mount"):
        q.check_mount(folder, folder)


def test_http_output_identity(monkeypatch):
    from vllm_cdna2.models.mistral5_nano import http_4k

    cpu = read(ARCHIVE)["cpu"]
    chat = dict(tokens=[4], finish="stop", template=digest([1, 2]), text="4")
    boundary = dict(tokens=[4] * 8, finish="length")
    choices = [
        dict(
            index=i,
            prompt_token_ids=q.CASES[name][1],
            token_ids=cpu[name]["tokens"],
            finish_reason="length",
            text="answer",
        )
        for i, name in enumerate(q.TIMED)
    ]

    def respond(path, **kwargs):
        if path == "completions":
            if kwargs.get("expected_status") == 400:
                assert len(kwargs["prompt"]) == 4097
                return dict(error={"message": "Maximum length is 4096"})
            if kwargs.get("ignore_eos"):
                assert len(kwargs["prompt"]) == 4088 and not kwargs["add_special_tokens"]
                return dict(
                    choices=[
                        dict(prompt_token_ids=kwargs["prompt"], token_ids=[4] * 8, finish_reason="length")
                    ],
                    usage=dict(total_tokens=4096),
                )
            return dict(choices=choices[::-1])
        return dict(
            prompt_token_ids=[1, 2],
            choices=[dict(token_ids=[4], finish_reason="stop", message={"content": "4"})],
        )

    monkeypatch.setattr(http_4k, "post", respond)
    assert http_4k.exercise(cpu, chat, boundary)["completions"] == choices
    rejected = False

    def stale_after_rejection(path, **kwargs):
        nonlocal rejected
        if rejected:
            return dict(choices=[choices[0], dict(choices[1], token_ids=[0])])
        rejected = kwargs.get("expected_status") == 400
        return respond(path, **kwargs)

    monkeypatch.setattr(http_4k, "post", stale_after_rejection)
    with pytest.raises(ValueError, match="completion mismatch"):
        http_4k.exercise(cpu, chat, boundary)
    monkeypatch.setattr(http_4k, "post", respond)
    with pytest.raises(ValueError, match="4K"):
        http_4k.exercise(cpu, chat, dict(tokens=[5] * 8, finish="length"))
    choices[1]["prompt_token_ids"] = choices[0]["prompt_token_ids"]
    with pytest.raises(ValueError):
        http_4k.exercise(cpu, chat, boundary)


def test_timeout_and_expired_run(tmp_path):
    now = iter([0, 1, 2, 5101])
    with pytest.raises(ValueError, match="Late"):
        run_4k.schedule(successful, tmp_path, 5100, lambda: next(now))
    assert read(tmp_path / "status.json")["order"] == ["verify"]
    with pytest.raises(ValueError):
        run_4k.supervise(NS(approved_run="expired", out=tmp_path / "expired", stop_epoch=1))
    assert not (tmp_path / "expired").exists()


def fixture(schedule=None):
    # First draft rejected, then accepted, then another token consumed after acceptance.
    serial = []
    for step in range(5):
        for i, kind, moe in layers():
            value = f"{i}/{step}"
            row = dict(layer=i, residual=[value], routes=[[i]] if moe else [])
            if kind == "M":
                row.update(conv=value, memory=value)
            elif kind == "*":
                row.update(kv=value, keys=value, scales=value)
            serial.append(row)
    actual = deepcopy(serial[:44])
    for start, used, width in schedule or [(1, 1, 2), (2, 1, 2), (4, 2, 1)]:
        for j, (i, kind, moe) in enumerate(layers()):
            group = [serial[(start + t) * 44 + j] for t in range(width)]
            row = dict(
                layer=i,
                residual=[r["residual"][0] for r in group],
                routes=[r["routes"][0] for r in group] if moe else [],
            )
            if kind == "M":
                row.update(
                    incoming=used, conv=[r["conv"] for r in group], memory=[r["memory"] for r in group]
                )
            elif kind == "*":
                row.update(ends=list(range(6 + start, 6 + start + width)))
                for k in ("kv", "keys", "scales"):
                    row[k] = [r[k] for r in group]
            actual.append(row)
    return serial, actual


@pytest.mark.parametrize("key", ["conv", "memory", "keys", "scales", "kv", "routes", "residual", "incoming"])
def test_native_rollback_requires_committed_state(key):
    serial, actual = fixture()
    windows = rollback.verify(serial, actual, 6, 5, 1)
    assert windows[0]["resumed_after_rejection"] and windows[1]["committed"] == 2
    assert q.rollback_gate(dict.fromkeys(q.CASES, windows))["acceptance"] == 0.5
    with pytest.raises(ValueError):
        q.rollback_gate(dict.fromkeys(q.CASES, windows[1:]))
    row = next(r for r in actual[88:132] if r.get(key))
    if key == "incoming":
        row[key] = 2
    else:
        row[key][0] = "stale"
    with pytest.raises(ValueError):
        rollback.verify(serial, actual, 6, 5, 1)


@pytest.mark.parametrize("depth", [2, 3])
def test_partial_acceptance_resumes_from_last_committed_snapshot(depth):
    serial, actual = fixture([(1, 1, depth + 1), (3, 2, 2)])
    recurrent = next(row for row in actual[44:88] if "memory" in row)
    recurrent["memory"][2] = "discarded"
    windows = rollback.verify(serial, actual, 6, 5, depth)
    assert windows[0]["committed"] == 2 and windows[0]["resumed_after_rejection"]
    resumed = next(row for row in actual[88:] if "memory" in row)
    resumed["memory"][0] = "discarded"
    with pytest.raises(ValueError, match="Rollback memory"):
        rollback.verify(serial, actual, 6, 5, depth)


def test_terminal_lookahead_cannot_supply_a_committed_decision():
    serial, actual = fixture()
    expected = rollback.verify(serial, actual, 6, 5, 1)
    extra = deepcopy(actual[-44:])
    for row in extra:
        if "ends" in row:
            row["ends"] = [11]
        if "incoming" in row:
            row["incoming"] = 1
        row["residual"] = ["uncommitted"]
    assert rollback.verify(serial, actual + extra, 6, 5, 1) == expected
    with pytest.raises(ValueError, match="terminal lookahead"):
        rollback.verify(serial, actual + extra + extra, 6, 5, 1)
    next(row for row in extra if "incoming" in row)["incoming"] = 2
    with pytest.raises(ValueError, match="rollback offset"):
        rollback.verify(serial, actual + extra, 6, 5, 1)


def test_graph_prefixes_cover_every_scored_row_and_one_clipped_lookahead():
    def frame(start, used):
        return [{"ends": list(range(start + 7, start + 10))}] * 8 + [{"incoming": used}] * 32

    frames = [frame(1, 1), frame(3, 2), frame(6, 3)]
    expected = [(1, 2), (3, 3), (6, 2)]
    assert rollback.graph_prefixes(frames, 7, 8, 2) == expected
    assert rollback.graph_prefixes(frames + [frame(9, 3)], 7, 8, 2) == expected + [(9, 0)]
    for bad in [
        frames[:-1],
        frames[1:],
        frames + [frame(9, 2)],
        frames + [frame(10, 4)],
        frames + [frame(9, 3), frame(10, 1)],
    ]:
        with pytest.raises(ValueError):
            rollback.graph_prefixes(bad, 7, 8, 2)
    frames[1][0] = {"ends": [10, 11, 13]}
    with pytest.raises(ValueError, match="KV"):
        rollback.graph_prefixes(frames, 7, 8, 2)


@pytest.mark.parametrize("used", [1, 2])
def test_dynamic_graph_transition_uses_previous_width(used):
    def frame(start, width, incoming):
        return [{"ends": list(range(7 + start, 7 + start + width))}] * 8 + [{"incoming": incoming}] * 32

    frames = [frame(1, 2, 1), frame(1 + used, 1, used), frame(2 + used, 1, 1)]
    assert rollback.graph_prefixes(frames, 7, 3 + used, 1, fallback=True) == [
        (1, used),
        (1 + used, 1),
        (2 + used, 1),
    ]
    with pytest.raises(ValueError):
        rollback.graph_prefixes(frames, 7, 3 + used, 1)
    for invalid in [frame(2 + used, 2, 1), frame(3 + used, 1, 2), frame(2 + used, 1, 2)]:
        with pytest.raises(ValueError):
            rollback.graph_prefixes(frames[:2] + [invalid], 7, 3 + used, 1, fallback=True)


@pytest.mark.parametrize("failure", [503, "truncated", TimeoutError, InterruptedError])
def test_http_closes_failed_request_before_retry(monkeypatch, failure):
    from vllm_cdna2.models.mistral5_nano import http_4k

    closed = []

    class Connection:
        def __init__(self, host, port, timeout):
            self.status = 503 if failure == 503 else 200

        def request(self, *args):
            if failure in (TimeoutError, InterruptedError):
                raise failure

        def getresponse(self):
            return self

        def read(self):
            return b'{"ok":' if failure == "truncated" else b'{"ok":true}'

        def close(self):
            closed.append(self.status)

    monkeypatch.setattr(http_4k, "HTTPConnection", Connection)
    with pytest.raises(failure if isinstance(failure, type) else ValueError):
        http_4k.post("completions")
    assert closed == [503 if failure == 503 else 200]
    failure = None
    assert http_4k.post("completions") == {"ok": True}
    assert len(closed) == 2
