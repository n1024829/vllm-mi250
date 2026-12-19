"""No VM, local server, network access, GPU or model downloads."""
import hashlib
import importlib.util
import io
import json
import threading
import time
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from cdna2.io import rows, sha
from scripts.mi210 import nano_package as package, nano_transfer as nt


def test_offline_release_and_allowances(tmp_path):
    builds = [tmp_path/"first", tmp_path/"second"]
    assert package.freeze(builds[0]) == package.freeze(builds[1])
    with ZipFile(builds[0]/"nano-transfer.zip") as archive:
        assert set(archive.namelist()) == {"nano-plan.json", "config.json", "nano_transfer.py"}
        raw, config = archive.read("nano-plan.json"), archive.read("config.json")
    plan = nt.check_plan(raw, config)
    assert plan["execution_authorized"] is False
    assert plan["transfer_cap_bytes"] == 72*nt.GIB
    assert plan["other_cap_bytes"] == plan["evidence_cap_bytes"] == 8*nt.GIB
    sizes = [v["size"] for v in plan["files"].values()]
    assert len(sizes) == 7 and sum(sizes) == plan["payload_bytes"] == 63329284335
    requests = sum((size+nt.CHUNK-1)//nt.CHUNK for size in sizes)
    assert sum(sizes)+requests*nt.OVERHEAD < plan["nano_cap_bytes"] == 64*nt.GIB
    assert plan["other_cap_bytes"]+plan["nano_cap_bytes"] == plan["transfer_cap_bytes"]
    for inputs in [(raw+b" ", config), (raw, config+b" ")]:
        with pytest.raises(ValueError):
            nt.check_plan(*inputs)


def test_extracted_kit_stages_seven_files_then_reuses_them(tmp_path, monkeypatch):
    release = tmp_path/"release"
    package.freeze(release)
    with ZipFile(release/"nano-transfer.zip") as archive:
        archive.extractall(release)
    spec = importlib.util.spec_from_file_location("standalone", release/"nano_transfer.py")
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    monkeypatch.setattr(worker.shutil, "disk_usage", lambda _: SimpleNamespace(free=nt.MIN_FREE))
    calls = []

    def get(req, timeout):
        # Whole-file 200 for small metadata, including a chunked response.
        assert req.get_header("Range") is None
        body = req.full_url.split("/")[-1].encode()
        calls.append(body)
        response = io.BytesIO(body)
        response.status = 200
        response.headers = {}
        return response

    monkeypatch.setattr(worker.urllib.request, "build_opener", lambda *_: SimpleNamespace(open=get))
    for i in [0, 1]:
        run = tmp_path/f"run{i}"
        run.mkdir()
        now = int(time.time())
        stage = worker.Transfer(run, tmp_path/"models", end=now+20000, cutoff=now+3600, protect=lambda: True)
        for name, meta in stage.plan["files"].items():
            meta.update(size=len(name), sha256=hashlib.sha256(name.encode()).hexdigest())
        stage.plan["payload_bytes"] = sum(len(k) for k in stage.plan["files"])
        drain(stage)
        assert stage.ready and len(calls) == 7
        assert len(rows(stage.ledger)) == (7 if i == 0 else 0)
        assert {p.name for p in stage.model.iterdir()} == set(stage.plan["files"]) | {"config.json"}


DATA = b"abcdefghijklmnopqrst"
NAME = "weights.safetensors"


@pytest.fixture
def setup(tmp_path, monkeypatch):
    kit = tmp_path/"kit"
    kit.mkdir()
    for name, value in package.payload().items():
        (kit/name).write_bytes(value)
    monkeypatch.setattr(nt.shutil, "disk_usage", lambda _: SimpleNamespace(free=nt.MIN_FREE))
    calls = []

    def respond(request, timeout):
        assert timeout == 10 and request.full_url.endswith("/"+NAME)
        assert request.get_header("Accept-encoding") == "identity"
        start, end = map(int, request.get_header("Range")[6:].split("-"))
        calls.append((start, end))
        response = io.BytesIO(DATA[start:end+1])
        response.status = 206
        response.headers = {"Content-Range": f"bytes {start}-{end}/{len(DATA)}",
                            "Content-Length": str(end-start+1)}
        return response

    opener = SimpleNamespace(open=respond)
    monkeypatch.setattr(nt.urllib.request, "build_opener", lambda *_: opener)

    def create(run="session", **kwargs):
        path = tmp_path/run
        path.mkdir(exist_ok=True)
        now = int(time.time())
        settings = dict(end=now+16000, cutoff=now+3600, protect=lambda: True)
        stage = nt.Transfer(path, tmp_path/"weights", kit=kit, **(settings | kwargs))
        # Only the test fixture substitutes a tiny synthetic file after pin checks.
        stage.plan["files"] = {NAME: dict(size=len(DATA), sha256=hashlib.sha256(DATA).hexdigest())}
        stage.plan["payload_bytes"] = len(DATA)
        return stage

    return create, calls, opener


def drain(stage, phase="catch-up"):
    with stage.window(phase) as worker:
        worker.join(5)
        assert not worker.is_alive()
    assert not stage.active


def test_window_scope_and_final_verification(setup, monkeypatch):
    create, calls, opener = setup
    stage = create()
    monkeypatch.setattr(nt, "CHUNK", 8)
    for bad in ("timing", "profile", "warmup", "load", "unknown"):
        with pytest.raises(ValueError), stage.window(bad):
            pytest.fail("Allowed a measured interval")
    assert not calls
    # Hold the first response until the Mini control is about to exit. The
    # next measured arm must wait for the last in-flight write to drain.
    respond = opener.open
    started = threading.Event()
    gate = threading.Event()

    def slow(req, timeout):
        started.set()
        assert gate.wait(3)
        return respond(req, timeout)

    opener.open = slow
    with pytest.raises(RuntimeError, match="control ended"):
        with stage.window("untimed-checks") as worker:
            assert started.wait(3)
            with pytest.raises(ValueError), stage.window("review"):
                pytest.fail("Second worker")
            threading.Timer(.05, gate.set).start()
            raise RuntimeError("control ended")
    assert not worker.is_alive() and not stage.active and not stage.ready
    assert calls == [(0, 7)] and stage.received == 8
    assert not (stage.model/NAME).exists()
    drain(stage, "review")
    assert stage.ready and not stage.failure and calls == [(0, 7), (8, 15), (16, 19)]
    assert (stage.model/NAME).read_bytes() == DATA
    assert not (stage.store/(NAME+".part")).exists()
    assert sha(stage.model/"config.json") == stage.plan["config_sha256"]
    assert [r["event"] for r in rows(stage.log)] == ["start", "idle"]*2
    assert sum(r["bytes"] for r in rows(stage.ledger)) == stage.used == len(DATA)+3*nt.OVERHEAD
    assert rows(stage.run/"nano-ready.jsonl")[0]["charged_bytes"] == stage.used


@pytest.mark.parametrize("issue", ["status", "bounds", "length", "encoding", "short", "digest"])
def test_reject_download_and_preserve_charge(setup, monkeypatch, issue):
    create, calls, opener = setup
    stage = create()
    monkeypatch.setattr(nt, "CHUNK", 8)
    respond = opener.open

    def broken(req, timeout):
        assert rows(stage.ledger)[-1]["bytes"] >= nt.OVERHEAD
        response = respond(req, timeout)
        if issue == "status":
            response.status = 200
        elif issue == "bounds":
            response.headers["Content-Range"] = "bytes 1-8/20"
        elif issue == "length":
            response.headers["Content-Length"] = "300"
        elif issue == "encoding":
            response.headers["Content-Encoding"] = "gzip"
        elif issue == "short":
            response.truncate(2)
        else:
            response.write(b"X")
            response.seek(0)
        return response

    opener.open = broken
    drain(stage)
    assert stage.failure == "ValueError" and not stage.ready
    assert not (stage.model/NAME).exists() and not (stage.run/"nano-ready.jsonl").exists()
    assert len(calls) == (3 if issue == "digest" else 1)
    assert stage.used == sum(r["bytes"] for r in rows(stage.ledger))


@pytest.mark.parametrize("corrupt", [True, False])
def test_interrupted_session_and_resume(setup, monkeypatch, corrupt):
    create, calls, opener = setup
    stage, later = create(), create("next")
    monkeypatch.setattr(nt, "CHUNK", 8)
    respond = opener.open

    def interrupt(req, timeout):
        if calls:
            raise TimeoutError("private URL must not appear in logs")
        return respond(req, timeout)

    opener.open = interrupt
    drain(stage)
    assert stage.failure == "TimeoutError" and len(rows(stage.ledger)) == 2
    assert "private URL" not in stage.log.read_text()
    opener.open = respond
    if corrupt:
        (stage.store/(NAME+".part")).write_bytes(b"x"*8)
    drain(later)
    if corrupt:
        assert later.failure and calls == [(0, 7)]
    else:
        assert later.ready and calls == [(0, 7), (8, 15), (16, 19)]


def test_refuse_unprotected_expired_or_unfunded_window(setup, monkeypatch):
    create, calls, _ = setup
    with pytest.raises(ValueError):
        create(end=int(time.time())+nt.RESERVE)
    with pytest.raises(TimeoutError):
        drain(create(cutoff=0))
    with pytest.raises(PermissionError):
        drain(create(protect=lambda: False))
    stage = create()
    stage.used = nt.NANO_CAP-nt.OVERHEAD-len(DATA)+1
    drain(stage)
    assert stage.failure and not rows(stage.ledger)
    low = create("low")
    monkeypatch.setattr(nt.shutil, "disk_usage", lambda _: SimpleNamespace(free=nt.MIN_FREE-1))
    drain(low)
    assert low.failure and not calls
    stopped = create("stopped")
    (stopped.run/"halt").touch()
    with pytest.raises(TimeoutError):
        drain(stopped)
    assert not calls
