"""Offline submission, dependency and receipt checks for the Nano Slurm batch."""

import json
from types import SimpleNamespace

import pytest

from scripts import pr_night as night
from scripts import pr_night_nano as nano


def drafts():
    return [
        dict(number=n, head=dict(sha=head), labels=[dict(name="ready-gpu")])
        for n, (head, _) in nano.PINS.items()
    ]


def test_nano_access_is_separate():
    rows = drafts()
    assert set(night.nano_plan(rows, 50)) == set(nano.STAGES)
    assert not night.PROBES.keys() & nano.STAGES.keys()
    assert list(night.nano_plan(rows, 2)) == ["nano-graph", "nano-c1"]
    for pr in rows:
        if pr["number"] == 19:
            pr["head"]["sha"] = "e" * 40
        if pr["number"] == 21:
            pr["labels"].clear()
    assert list(night.nano_plan(rows, 50)) == ["nano-graph", "nano-c1"]
    with pytest.raises(ValueError):
        night.target_partition("nano-writers", "MI250")
    with pytest.raises(ValueError):
        night.slurm_args(".", "test", "nano-ref", needs=["123,afterany:1"])


@pytest.fixture
def batch(tmp_path, monkeypatch):
    c = night.NanoBatch(tmp_path, SimpleNamespace(max_jobs=13, authored=False), "tester")
    for name in nano.STAGES:
        (tmp_path / name).mkdir()
    monkeypatch.setattr(night, "check_head", lambda pr, *_: pr)
    monkeypatch.setattr(night, "api", lambda *a: dict(id=1))
    monkeypatch.setattr(c, "report_result", lambda *a: None)
    return c


def test_submit_every_stage_before_waiting(batch, monkeypatch):
    submitted = {}

    def run(command, *args, **kwargs):
        assert command == "sbatch"
        stage = args[-1]
        spec = nano.STAGES[stage]
        assert "--gres=gpu:1" in args and f"--time={spec.minutes}" in args
        assert f"--partition={spec.partition}" in args
        assert "--no-requeue" in args
        if spec.needs:
            assert "--dependency=afterok:" + ":".join(submitted[k] for k in spec.needs) in args
            assert "--kill-on-invalid-dep=yes" in args
        else:
            assert not any(a.startswith("--dependency") for a in args)
        submitted[stage] = str(len(submitted) + 100)
        return submitted[stage] + ";cluster"

    monkeypatch.setattr(night, "run", run)
    batch.enqueue(night.nano_plan(drafts(), 50))
    assert len(submitted) == 13
    assert nano.read(batch.record)["batch"] == batch.active
    assert nano.read(batch.folder / "nano-ref/needs.json") == {"nano-ref-graph": submitted["nano-ref-graph"]}
    assert nano.read(batch.folder / "nano-integrated-ref/needs.json") == {
        "nano-integrated-graph": submitted["nano-integrated-graph"]
    }
    assert {"nano-ref-graph", "nano-ref"} <= set(nano.STAGES["nano-wide"].needs)
    monkeypatch.setattr(night, "run", lambda *a, **k: "")
    monkeypatch.setattr(night, "account", lambda job: ("CANCELLED", "0:0", "MI250"))
    batch.monitor()
    assert not batch.record.exists()


def test_partial_rejection_keeps_accepted_jobs(batch, monkeypatch):
    def submit(*args, **kwargs):
        if args[-1] == "nano-c1":
            raise ValueError("sbatch exited 1")
        return "23"

    monkeypatch.setattr(night, "run", submit)
    with pytest.raises(ValueError):
        batch.enqueue(night.nano_plan(drafts(), 50))
    assert list(nano.read(batch.record)["batch"]) == ["nano-graph"]
    monkeypatch.setattr(night, "cancel", lambda *_: None)
    batch.cancel_batch()
    assert not batch.record.exists()


def test_stop_keeps_uncertain_job(batch, monkeypatch):
    monkeypatch.setattr(night, "run", lambda *a, **k: "uncertain")
    with pytest.raises(night.Stop):
        batch.enqueue(night.nano_plan(drafts(), 50))
    batch.cancel_batch()
    assert nano.read(batch.record)["batch"]["nano-graph"]["job"] is None


def test_changed_label_prevents_submission(batch, monkeypatch):
    monkeypatch.setattr(night, "check_head", lambda pr, *_: dict(pr, labels=[]))
    with pytest.raises(ValueError):
        batch.enqueue(night.nano_plan(drafts(), 50))
    assert not batch.record.exists()


def graph_summary(n):
    return dict(
        passed=True,
        rollback=True,
        manifest=nano.PINS[n][1],
        wheel="b" * 64,
        stages=["first", "reverse", "http-four", "restore", "http-two"],
    )


def test_receipt_cannot_move_between_jobs_or_wheels(tmp_path, monkeypatch):
    wheel = "b" * 64
    monkeypatch.setattr(nano, "verify_bundle", lambda *_: ("example.whl", wheel))
    name = "nano-ref-graph"
    dest = tmp_path / "results"
    dest.mkdir()
    summary = graph_summary(19)
    night.write(dest / "summary.json", summary)
    night.write(
        tmp_path / "receipt.json", nano.receipt(name, (dest / "summary.json").read_bytes(), "123", wheel)
    )
    assert nano.check_receipt(name, tmp_path, "123", tmp_path) == (dest / "summary.json").read_bytes()
    with pytest.raises(ValueError):
        nano.check_receipt(name, tmp_path, "124", tmp_path)
    with pytest.raises(ValueError):
        nano.check_receipt("nano-integrated-graph", tmp_path, "123", tmp_path)
    for patch in (dict(rollback=False), dict(stages=[]), dict(writer_policy="on"), dict(wheel="c" * 64)):
        night.write(dest / "summary.json", dict(summary, **patch))
        with pytest.raises(ValueError):
            nano.check_receipt(name, tmp_path, "123", tmp_path)


def test_model_check_does_not_read_shards(tmp_path):
    (tmp_path / "config.json").write_bytes(b"{}")
    plan = dict(config_sha256=nano.digest(tmp_path / "config.json"), files={"weights": dict(size=3)})
    (tmp_path / "weights").write_bytes(b"123")
    nano.check_model(tmp_path, plan)
    (tmp_path / "weights").write_bytes(b"12")
    with pytest.raises(ValueError):
        nano.check_model(tmp_path, plan)


def test_reject_changed_report_and_wheel(tmp_path, monkeypatch):
    kit = tmp_path / "kit"
    kit.mkdir()
    wheel = kit / "vllm_cdna2-example.whl"
    wheel.write_bytes(b"wheel")
    night.write(kit / "manifest.json", dict(wheel=wheel.name, files={wheel.name: nano.digest(wheel)}))
    monkeypatch.setitem(nano.PINS, 3, ("a" * 40, nano.digest(kit / "manifest.json")))
    report = tmp_path / "report.json"
    report.write_bytes(b"verified")
    monkeypatch.setattr(nano, "WRITERS", nano.digest(report))
    assert nano.verify_bundle(tmp_path, 3)[0] == wheel.name
    report.write_bytes(b"changed")
    with pytest.raises(ValueError, match="report"):
        nano.verify_bundle(tmp_path, 3)
    wheel.write_bytes(b"changed")
    with pytest.raises(ValueError, match="kit file"):
        nano.verify_bundle(tmp_path, 3)


def timing():
    return dict(minimum=1.0, median=2.0, maximum=3.0)


def reference_results():
    return dict(
        orders=[["serial", "concurrent"], ["concurrent", "serial"]],
        results={
            arm: dict(
                memory=dict(
                    cache_bytes=100,
                    peak_bytes=300,
                    peak_reserved=500,
                    free_bytes=1000,
                    total_bytes=1200,
                    allocator_slack=40,
                    transient_high_water=10,
                ),
                statistics=dict(
                    seconds=dict(minimum=5, median=6, maximum=7),
                    aggregate_tps=timing(),
                    users={
                        name: dict(
                            ttft=timing(), elapsed=dict(minimum=2, median=3, maximum=4), decode_tps=timing()
                        )
                        for name in ("english", "code", "french", "maths")
                    },
                ),
            )
            for arm in ("serial-1", "serial-2", "concurrent-1", "concurrent-2")
        },
    )


def finalist_results(option):
    rows = 1 if option == "c1" else 4
    batches = ("english", "code") if rows == 1 else ("english-code-french-maths",)

    def dispatch(phase, arm):
        count = (10 if rows == 1 else 2) if phase == "parity" else (8 if rows == 1 else 4)
        first = dict(body=62, head=62, finalist=62 if arm == option else 0, captures=int(arm == option))
        warm = dict(body=63, head=63, finalist=63 if arm == option else 0, captures=0)
        return [first] * count if phase == "parity" else [first] + [warm] * (count - 1)

    def measurements(batch):
        metrics = dict(
            batch_tps=dict(minimum=64 * rows / 3, median=32 * rows, maximum=64 * rows), elapsed=timing()
        )
        for user in batch.split("-"):
            metrics.update({user + suffix: timing() for suffix in ("_ttft", "_decode_tps", "_p95_s")})
        return metrics

    return dict(
        plan=dict(
            name=option,
            rows=rows,
            key="gdp-w1/score-w8/mix-w4/"
            + ("w1-w1-b16" if option == "c4-narrow" else "w1-w2-b32")
            + "/w2-w2-b8",
        ),
        screen="040a6a9b4600e60014fa189afac2ad5563f8e901332a975aa6a424911e129c7d",
        checkpoint="734979ee6f2e51b194a223139ce58b00f7a6dde2",
        reports={
            f"{phase}-{arm}": dict(
                name=arm,
                compiler={"triton": "test"},
                hardware="MI250",
                free_bytes=1000,
                peak_bytes=500,
                dispatch=dispatch(phase, arm),
                decisions=640,
                routes="e" * 64,
                timing={batch: measurements(batch) for batch in batches},
            )
            for phase in ("parity", "AB", "BA")
            for arm in ("off", option)
        },
    )


@pytest.mark.parametrize("name", nano.STAGES)
def test_dispatch(name, tmp_path, monkeypatch):
    stage = nano.STAGES[name]
    out = tmp_path / "out"
    out.mkdir()
    wheel = "b" * 64
    monkeypatch.setattr(nano, "verify_bundle", lambda *_: ("example.whl", wheel))
    calls = []
    previous = {k: tmp_path / k for k in stage.needs}

    def invoke(module, *args, capture=False):
        calls.append((module, args))
        if stage.source == nano.SCREEN:
            assert "--approved-synthetic" in args
            return json.dumps(dict(status="complete", rollback="passed", wheel=wheel))
        if stage.source == nano.COMPARE:
            if args[0] == "compare":
                return json.dumps(
                    dict(
                        order=["off", stage.option, stage.option, "off"],
                        exact_steps=14,
                        rows=1 if stage.option == "b64w1" else 4,
                    )
                )
            return
        summary = graph_summary(stage.pr)
        if stage.source == nano.REFERENCE:
            assert args[-1] == previous[stage.needs[0]]
            summary.update(reference_results())
        elif stage.source == nano.MODEL:
            assert module == "vllm_cdna2.models.mistral5_nano.run_finalist_model"
            assert args[0] == stage.option and "run" in args
            if stage.needs:
                assert args[2:6] == (
                    "--capacity",
                    previous["nano-ref"],
                    "--graph",
                    previous["nano-ref-graph"],
                )
            summary.update(finalist_results(stage.option))
        elif stage.option:
            assert args[-2:] == ("--writers", stage.option)
            summary["writer_policy"] = stage.option
        (out / "results").mkdir()
        night.write(out / "results/summary.json", summary)

    monkeypatch.setattr(nano, "invoke", invoke)
    nano.execute(name, tmp_path, out, tmp_path / "model", previous, "456")
    nano.check_receipt(name, out, "456", tmp_path)
    if stage.source == nano.COMPARE:
        assert [args[-2] for _, args in calls[:-1]] == ["off", stage.option, stage.option, "off"]
        assert calls[-1][1][0] == "compare"
    else:
        assert len(calls) == 1


def test_self_consistent_wrong_wheel_cannot_qualify(tmp_path):
    # Use a real sealed synthetic bundle rather than a mocked digest comparison.
    sha = "a" * 40
    kit = tmp_path / "nano" / sha / "kit"
    kit.mkdir(parents=True)
    wheel = kit / "vllm_cdna2-example.whl"
    wheel.write_bytes(b"expected")
    night.write(kit / "manifest.json", dict(wheel=wheel.name, files={wheel.name: nano.digest(wheel)}))
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(nano.PINS, 19, (sha, nano.digest(kit / "manifest.json")))
        (tmp_path / "results").mkdir()
        raw = json.dumps(graph_summary(19)).encode()
        (tmp_path / "results/summary.json").write_bytes(raw)
        night.write(tmp_path / "receipt.json", nano.receipt("nano-ref-graph", raw, "12", "b" * 64))
        with pytest.raises(ValueError, match="Wrong Nano build"):
            nano.check_receipt("nano-ref-graph", tmp_path, "12", tmp_path)


@pytest.mark.parametrize("raw", [b"[]", b'{"job":"1","job":"2"}', b'{"x":NaN}', b'{"x":1e309}', b"{"])
def test_ambiguous_evidence(raw):
    with pytest.raises(ValueError):
        nano.parse(raw)


@pytest.mark.parametrize("bad", ["labels", "reports", "device", "dispatch", "timing", "routes", "parity"])
def test_six_arms_alone_are_insufficient(bad):
    summary = {**graph_summary(20), **finalist_results("c4-wide")}
    reports = summary["reports"]
    if bad == "labels":
        reports["BA-other"] = reports.pop("BA-off")
    if bad == "reports":
        summary["reports"] = [0] * 6
    if bad == "device":
        reports["AB-off"]["hardware"] = "MI210"
    if bad == "dispatch":
        reports["BA-c4-wide"]["dispatch"][0]["finalist"] = 0
    if bad == "timing":
        reports["AB-off"]["timing"]["english-code-french-maths"]["batch_tps"]["median"] = 0
    if bad == "routes":
        reports["parity-c4-wide"]["routes"] = "f" * 64
    if bad == "parity":
        summary["passed"] = False
    with pytest.raises(ValueError):
        nano.validate_summary(nano.STAGES["nano-wide"], summary, "b" * 64)


@pytest.mark.parametrize("bad", ["checkpoint", "screen", "key", "width", "failure"])
def test_reject_unrelated_or_failed_finalist(bad):
    summary = {**graph_summary(20), **finalist_results("c1")}
    if bad in ("checkpoint", "screen"):
        summary[bad] = "0" * len(summary[bad])
    elif bad == "key":
        summary["plan"]["key"] = finalist_results("c4-narrow")["plan"]["key"]
    elif bad == "width":
        summary["plan"]["rows"] = True
    else:
        summary["status"] = "failed"
    with pytest.raises(ValueError):
        nano.validate_summary(nano.STAGES["nano-c1"], summary, "b" * 64)


@pytest.mark.parametrize("free", [True, 0.5, -1])
def test_reference_demands_positive_byte_count(free):
    summary = {**graph_summary(19), **reference_results()}
    summary["results"]["serial-2"]["memory"]["free_bytes"] = free
    with pytest.raises(ValueError):
        nano.validate_summary(nano.STAGES["nano-ref"], summary, "b" * 64)


@pytest.mark.parametrize("fault", [None, "account", "marker", "receipt", "job", "copy", "needs"])
def test_child_reporting_requires_verified_parent(batch, monkeypatch, fault):
    messages = []
    monkeypatch.setattr(batch, "report_result", lambda *args: messages.append(args[2]))
    monkeypatch.setattr(nano, "verify_bundle", lambda *_: ("example.whl", "b" * 64))
    parent, child = "nano-ref-graph", "nano-ref"

    def stage(name, job, summary):
        path = batch.folder / name
        sha = nano.PINS[19][0]
        log = f"commit {sha} on MI250 job {job}\nPR_NIGHT_STARTED {name}\nPR_NIGHT_PASS {name} {sha}\n"
        (path / "slurm.log").write_text(log)
        evidence = path / "evidence"
        (evidence / "results").mkdir(parents=True)
        raw = json.dumps(summary).encode()
        (evidence / "results/summary.json").write_bytes(raw)
        night.write(evidence / "receipt.json", nano.receipt(name, raw, job, "b" * 64))
        batch.active[name] = dict(job=job, message="Plan", comment=1)
        return raw

    raw = stage(parent, "12", graph_summary(19))
    stage(child, "13", {**graph_summary(19), **reference_results()})
    first, second = batch.folder / parent, batch.folder / child
    night.write(first / "needs.json", {})
    night.write(second / "needs.json", {parent: "14" if fault == "needs" else "12"})
    (second / "inputs").mkdir()
    (second / "inputs" / parent).write_bytes(raw + (b" " if fault == "copy" else b""))
    if fault == "receipt":
        (first / "evidence/receipt.json").write_bytes(b"{")
    if fault == "marker":
        with (first / "slurm.log").open("a") as f:
            f.write("PR_NIGHT_STARTED nano-ref-graph\n")
    if fault == "job":
        log = first / "slurm.log"
        log.write_text(log.read_text().replace("job 12", "job 14"))
    # Child accounting arrives first. It must wait for the parent.
    queues = iter(["12", ""])
    monkeypatch.setattr(night, "run", lambda *a, **k: next(queues))
    monkeypatch.setattr(night.time, "sleep", lambda *_: None)
    monkeypatch.setattr(
        night,
        "account",
        lambda job: (
            ("FAILED", "1:0", "MI250")
            if job == "12" and fault == "account"
            else ("COMPLETED", "0:0", "MI250")
        ),
    )
    batch.monitor()
    assert len(messages) == 2
    assert ("**Passed**" in messages[0]) == (fault in (None, "copy", "needs"))
    assert ("**Passed**" in messages[1]) == (fault is None)
    assert (child in batch.verified) == (fault is None)


def test_conflicting_accounting_rows(monkeypatch):
    monkeypatch.setattr(night, "run", lambda *a, **k: "12|COMPLETED|0:0|MI250\n12|FAILED|1:0|MI250")
    assert night.account("12") == ("UNKNOWN", "", None)


@pytest.mark.parametrize(
    "fault",
    [
        {"cache_bytes": 301},
        {"free_bytes": 1201},
        {"allocator_slack": -1},
        {"total_bytes": True},
        {"peak_bytes": 501},
        {"transient_high_water": 301},
    ],
)
def test_reference_rejects_impossible_memory(fault):
    summary = {**graph_summary(19), **reference_results()}
    summary["results"]["concurrent-2"]["memory"].update(fault)
    with pytest.raises(ValueError, match="memory"):
        nano.validate_summary(nano.STAGES["nano-ref"], summary, "b" * 64)


def test_reference_rejects_completion_before_first_token():
    summary = {**graph_summary(19), **reference_results()}
    summary["results"]["serial-1"]["statistics"]["users"]["code"]["elapsed"] = timing()
    with pytest.raises(ValueError, match="duration"):
        nano.validate_summary(nano.STAGES["nano-ref"], summary, "b" * 64)


@pytest.mark.parametrize("fault", ["work", "headroom", "peak", "overflow"])
def test_finalist_rejects_inconsistent_performance(fault):
    summary = {**graph_summary(20), **finalist_results("c1")}
    arm = summary["reports"]["BA-c1"]
    if fault == "work":
        arm["timing"]["english"]["batch_tps"]["median"] = 40
    elif fault == "overflow":
        arm["timing"]["english"]["elapsed"]["maximum"] = 10**400
    else:
        arm["peak_bytes" if fault == "peak" else "free_bytes"] = 0
    with pytest.raises(ValueError):
        nano.validate_summary(nano.STAGES["nano-c1"], summary, "b" * 64)
