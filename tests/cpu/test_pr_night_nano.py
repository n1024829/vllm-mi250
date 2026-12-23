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


def test_receipt_cannot_move_between_jobs_or_wheels(tmp_path):
    name = "nano-ref-graph"
    dest = tmp_path / "results"
    dest.mkdir()
    summary = graph_summary(19)
    night.write(dest / "summary.json", summary)
    night.write(tmp_path / "receipt.json", nano.receipt(name, tmp_path, "123"))
    assert nano.check_receipt(name, tmp_path, "123") == dest / "summary.json"
    with pytest.raises(ValueError):
        nano.check_receipt(name, tmp_path, "124")
    with pytest.raises(ValueError):
        nano.check_receipt("nano-integrated-graph", tmp_path, "123")
    for patch in (dict(rollback=False), dict(stages=[]), dict(writer_policy="on"), dict(wheel="c" * 64)):
        night.write(dest / "summary.json", dict(summary, **patch))
        with pytest.raises(ValueError):
            nano.check_receipt(name, tmp_path, "123")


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
                return json.dumps(dict(order=["off", stage.option, stage.option, "off"], exact_steps=14))
            return
        summary = graph_summary(stage.pr)
        if stage.source == nano.REFERENCE:
            assert args[-1] == previous[stage.needs[0]]
            summary["orders"] = [["serial", "concurrent"], ["concurrent", "serial"]]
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
            summary.update(plan=dict(name=stage.option), reports=list(range(6)))
        elif stage.option:
            assert args[-2:] == ("--writers", stage.option)
            summary["writer_policy"] = stage.option
        (out / "results").mkdir()
        night.write(out / "results/summary.json", summary)

    monkeypatch.setattr(nano, "invoke", invoke)
    nano.execute(name, tmp_path, out, tmp_path / "model", previous, "456")
    nano.check_receipt(name, out, "456")
    if stage.source == nano.COMPARE:
        assert [args[-2] for _, args in calls[:-1]] == ["off", stage.option, stage.option, "off"]
        assert calls[-1][1][0] == "compare"
    else:
        assert len(calls) == 1
