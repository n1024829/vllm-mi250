"""No model or device. Replay the exact M2.25 filesystem contract."""

import json
from collections import Counter
from types import SimpleNamespace

import pytest

from scripts import nano_layout as run
from scripts import nano_layout_worker as worker


def write(path, data):
    path.write_text(json.dumps(data))


def launch(name, arm, stage):
    write(stage / "hardware.json", {"cus": 104})
    if arm == "blocks":
        write(stage / "blocks.json", dict(parity="passed", rollback="passed", timings=[{}] * 16))
        return
    row = dict(stage="complete", arm=arm, identity="model", passes=[{"digest": "same"}] * 2)
    write(stage / "result.json", row)
    if arm.startswith("combined"):
        assert (stage.parent / "verify/result.json").is_file()
        assert (stage.parent / "eager-1/result.json").is_file()
        write(stage / "dispatch.json", dict(routes="ordered"))
        value = int(arm[-1])
        write(
            stage / "summary.json",
            dict(
                peak_bytes=100 * value,
                cases={},
                boundary={
                    phase: dict.fromkeys(run.METRICS, scale * value)
                    for phase, scale in (("first", 10), ("warm", 1))
                },
            ),
        )


def test_fresh_process_orders_and_rollback(tmp_path):
    out = tmp_path / "run"
    run.schedule(out, launch, {})
    state = run.read(out / "status.json")
    assert state["status"] == "complete" and state["rollback"] == state["http"] == "passed"
    assert not state["production_enabled"]
    order = state["completed"]
    assert len(order) == 20
    assert [n for n, a in order if a == "combined-1"] == list(run.ORDER)
    assert [n for n, a in order if a == "combined-2"] == list(reversed(run.ORDER))
    assert [n for n, a in order if a == "http"] == list(run.ORDER)
    assert order[-3:] == [
        ["single-adaptive", "combined-2"],
        ["single-fixed", "combined-2"],
        ["single-row", "combined-2"],
    ]
    summary = state["statistics"]["single-adaptive"]
    assert summary["first"]["ttft"] == dict(forward=10, reverse=20, minimum=10, median=15, maximum=20)
    assert summary["warm"]["decode_tps"]["median"] == 1.5
    with pytest.raises(FileExistsError):
        run.schedule(out, launch, {})


@pytest.mark.parametrize("key", ["routes", "hardware", "failure", "passes", "identity", "rollback"])
def test_corrupt_receipt_stops_before_next_stage(tmp_path, key):
    seen = []

    def bad(name, arm, stage):
        seen.append((name, arm))
        launch(name, arm, stage)
        if name == "single-adaptive" and arm == "combined-1":
            if key == "routes":
                write(stage / "dispatch.json", dict(routes="wrong"))
            elif key == "hardware":
                write(stage / "hardware.json", {})
            elif key == "failure":
                raise ValueError("late")
            elif key == "passes":
                row = run.read(stage / "result.json")
                row[key][0]["digest"] = "bad"
                write(stage / "result.json", row)
        if name == "single-row" and arm == "verify" and key == "identity":
            write(stage / "result.json", dict(stage="complete", arm=arm, identity="other"))
        if arm == "blocks" and key == "rollback":
            write(stage / "blocks.json", dict(parity="passed", rollback="failed"))

    out = tmp_path / "stopped"
    with pytest.raises(ValueError):
        run.schedule(out, bad, {})
    state = run.read(out / "status.json")
    assert state["status"] == "stopped" and "statistics" not in state
    assert len(state["completed"]) + 1 == len(seen)


def test_clear_inherited_flags_and_keep_visibility():
    base = {run.W1: "8", run.W2: "16", run.SINGLE: "8/8", "ROCR_VISIBLE_DEVICES": "3"}
    adaptive = run.environment(base, "single-adaptive")
    assert adaptive[run.SINGLE] == "32/8"
    fixed = run.environment(adaptive, "single-fixed")
    assert run.SINGLE not in fixed and fixed[run.W1] == fixed[run.W2] == "32"
    assert run.environment(fixed, "single-row") == {"ROCR_VISIBLE_DEVICES": "3"}
    with pytest.raises(ValueError):
        run.environment(base, "layout-adaptive")


@pytest.mark.parametrize("kind", ["row", "fixed", "adaptive"])
def test_actual_projection_contract(kind):
    class Kernel:
        def __getitem__(self, grid):
            return lambda *args, **kwargs: None

    trace = worker.LaunchTrace(Kernel(), kind)
    for rows, chunks in ((512, 7), (504, 1), (1, 7)):
        for k, n, repeat in ((768, 4096, 10), (4096, 768, 1)):
            single = kind == "adaptive" and rows == 1
            width = 16 if kind == "row" else 8 if single and repeat == 1 else 32
            call = trace[rows * 10, n // width]
            for _ in range(chunks * 28):
                call(
                    None,
                    None,
                    None,
                    None,
                    None,
                    k,
                    n,
                    repeat,
                    width,
                    kind != "row",
                    STORAGE=32 if single else 0,
                )
    trace.validate()
    with pytest.raises(ValueError, match="Unexpected"):
        trace[10, 96](None, None, None, None, None, 4096, 768, 1, 8, True, STORAGE=0)
    trace.calls.clear()
    with pytest.raises(ValueError, match="Incomplete"):
        trace.validate()


def test_audit_is_removed_before_graph_timing(monkeypatch, tmp_path):
    from vllm_cdna2.models import mistral5_nano

    class Kernel:
        def __getitem__(self, grid):
            return lambda *args, **kwargs: None

    kernel = Kernel()
    mx = SimpleNamespace(_expert_four=kernel)
    monkeypatch.setattr(mistral5_nano, "ordered_mx", mx, raising=False)
    counts = Counter({("w1", 32): 10})
    bank = SimpleNamespace(tiles=(32, 32), ordered=SimpleNamespace(petit_dispatch=counts), observer=None)
    out = tmp_path / "single-adaptive/combined-1"
    base = tmp_path / "single-row/combined-1"
    for folder in (out, base, out.parent / "eager-1"):
        folder.mkdir(parents=True)
    row = dict(tokens=[42], finish="length", scores=[-0.25])
    write(out.parent / "eager-1/boundary.json", row)
    report = dict(passes=[dict(digest="decisions")] * 2)
    write(base / "result.json", report)
    routes = []
    for rows in [512] * 7 + [504] + [1] * 7:
        routes.extend((str(i), worker.digest([[0] * 10] * rows)) for i in range(28))
    write(base / "dispatch.json", dict(routes=worker.digest(routes)))

    def audit(engine, tag):
        assert tag == "route-audit" and mx._expert_four is not kernel
        for rows in [512] * 7 + [504] + [1] * 7:
            ids = SimpleNamespace(shape=(rows, 10), tolist=lambda n=rows: [[0] * 10] * n)
            for i in range(28):
                bank.observer(str(i), None, range(rows), ids, None, None)
                for k, n, repeat, width in ((768, 4096, 10, 32), (4096, 768, 1, 8 if rows == 1 else 32)):
                    mx._expert_four[rows * 10, n // width](
                        *([None] * 5), k, n, repeat, width, True, STORAGE=32 if rows == 1 else 0
                    )
        return row

    def measured(*args):
        assert bank.observer is None and mx._expert_four is kernel
        counts.update({("w1", 32): 504, ("w2", 32): 448, ("w2", 8): 56})
        return row

    monkeypatch.setattr(worker.worker, "nf_generate_boundary", audit)
    args = (None, SimpleNamespace(model=bank), out, report, None, lambda: None)
    assert worker.trace("adaptive", measured, *args) == row
    assert run.read(out / "dispatch.json")["measured"]["w2/8"] == 56
    with pytest.raises(ValueError, match="measured tile dispatch"):
        worker.trace("adaptive", lambda *a: row, *args)
    write(base / "dispatch.json", dict(routes="different"))
    with pytest.raises(ValueError, match="Different routed experts"):
        worker.trace("adaptive", measured, *args)


def test_seal_binds_each_wheel_and_harness(tmp_path):
    def put(p):
        p.write_bytes(b"fixture")
        return run.checksum(p)

    kits = {}
    for label, commit in run.COMMITS.items():
        kit = tmp_path / label
        kit.mkdir()
        wheel = "probe.whl"
        sha = put(kit / wheel)
        path = kit / "manifest.json"
        write(path, dict(wheel=wheel, files={wheel: sha}, historical_digests=dict.fromkeys("abcd", True)))
        kits[label] = dict(commit=commit, wheel=sha, manifest=run.checksum(path))
    path = tmp_path / "bundle.json"
    write(path, dict(probe=put(tmp_path / "mi210_nano_petit.py"), kits=kits))
    seal = run.checksum(path)
    assert set(run.verify_bundle(tmp_path, seal)[1]) == set(run.COMMITS)
    (kit / wheel).write_bytes(b"other")
    with pytest.raises(ValueError, match="Changed kit file"):
        run.verify_bundle(tmp_path, seal)


def test_worker_rejects_missing_allocation(monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    with pytest.raises(ValueError, match="Slurm"):
        worker.main()


def test_worker_uses_stock_verifier_and_keeps_assigned_device(monkeypatch, tmp_path):
    import sys

    props = SimpleNamespace(name="MI250", multi_processor_count=104, gcnArchName="gfx90a", total_memory=100)
    torch = SimpleNamespace(
        __version__="fake",
        version=SimpleNamespace(hip="fake"),
        cuda=SimpleNamespace(get_device_properties=lambda _: props),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(worker.worker, "check_environment", lambda _: None)
    monkeypatch.setattr(worker.run_4k, "verify", lambda *a: None)
    monkeypatch.setattr(worker.run_4k, "ENV", dict(worker.run_4k.ENV))
    monkeypatch.setattr(
        worker.os,
        "environ",
        dict(
            worker.os.environ,
            SLURM_JOB_ID="99",
            M225_WORKER="1",
            NANO_RUN_ID="single-row",
            ROCR_VISIBLE_DEVICES="3",
        ),
    )
    folder = tmp_path / "single-row"
    (folder / "verify").mkdir(parents=True)
    monkeypatch.setattr(sys, "argv", ["test", "model", "kit", "abc", str(folder), "verify"])

    def verify():
        assert sys.argv[1:] == ["worker", "model", "kit", "abc", str(folder), "verify"]
        assert worker.os.environ["ROCR_VISIBLE_DEVICES"] == "3"
        write(
            folder / "verify/result.json",
            dict(
                stage="complete",
                manifest="abc",
                arm="verify",
                identity=dict(reference=worker.perf.REFERENCE_SHA256),
            ),
        )

    monkeypatch.setattr(worker.run_4k, "main", verify)
    worker.main()
