"""No devices or Docker. Advance a simulated rental clock only."""

from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as NS
from zipfile import ZipFile

import pytest

from vllm_cdna2.models.mistral5_nano import mini_4k, session


class Simulation:
    def __init__(self, root, *, cap=150, failure=None, durations=(81, 20, 81)):
        self.root = root
        self.remaining = cap * 60 - session.RESERVE
        self.failure = failure
        self.durations = iter(durations)
        self.calls = []
        self.released = False

    def launch(self, name, budget, **kwargs):
        assert session.read(self.root / "session.json")["active"] == name
        self.calls.append((name, budget, kwargs))
        seconds = 60 * next(self.durations)
        assert seconds <= budget <= self.remaining
        self.remaining -= seconds
        if name == "nano" and self.failure:
            return dict(status="stopped", repair=self.failure, target_checks="pending")
        if name == "mini":
            self.released = True
        if kwargs.get("focus"):
            return dict(status="diagnostic")
        return dict(status="complete", target_checks="passed")

    def sleep(self, seconds):
        self.remaining -= seconds

    def release(self):
        assert self.released
        return "replacement"

    def run(self, release=None):
        return session.coordinate(
            self.root, self.launch, release or self.release, lambda: self.remaining, self.sleep
        )


@pytest.mark.parametrize("cap", [120, 150])
def test_clean_run_has_no_idle_or_retry(tmp_path, cap):
    sim = Simulation(tmp_path, cap=cap)
    state = sim.run()
    assert sim.calls == [("nano", 5100, {}), ("mini", 1200, {})]
    assert sim.remaining == (cap - 5 - 101) * 60
    assert state["status"] == "complete" and not state["production_enabled"]


def test_early_failure_new_build_full_attempt(tmp_path):
    sim = Simulation(tmp_path, failure="target-1", durations=(18, 20, 81))
    state = sim.run()
    assert state["order"] == ["nano", "mini", "retry"]
    assert state["nano"]["status"] == "stopped"
    assert state["retest"] == "full" and state["status"] == "complete"
    assert sim.calls[-1] == ("retry", 5100, dict(fixed="replacement", focus=None))
    assert sim.remaining == 26 * 60


@pytest.mark.parametrize("stage", session.FOCUS_MIN)
def test_late_failure_is_diagnostic_only(tmp_path, stage):
    sim = Simulation(tmp_path, failure=stage, durations=(85, 20, 35))
    state = sim.run()
    assert sim.calls[-1] == ("retry", 2400, dict(fixed="replacement", focus=stage))
    assert state["target_checks"] == "incomplete"
    assert state["status"] == "incomplete" and state["retest"] == stage


@pytest.mark.parametrize("skip", [False, True])
def test_handoff_wait_bounded_and_skippable(tmp_path, skip):
    sim = Simulation(tmp_path, failure="http", durations=(29, 13))
    if skip:
        (tmp_path / "skip-fix").touch()
    state = sim.run(lambda: None)
    assert state["retest"] == "no approved fix" and state["status"] == "incomplete"
    assert sim.remaining == (103 if skip else 98) * 60


def test_short_window_never_waits_past_replay_floor(tmp_path):
    sim = Simulation(tmp_path, failure="mtp-2", durations=(84, 20), cap=120)
    state = sim.run(lambda: pytest.fail("No valid replay fits"))
    assert state["retest"] == "insufficient time"
    assert sim.remaining == 11 * 60


def test_failed_retest_never_loops(tmp_path):
    sim = Simulation(tmp_path, failure="target-1", durations=(11, 12, 10))
    original = sim.launch

    def launch(name, *args, **kwargs):
        result = original(name, *args, **kwargs)
        if name == "retry":
            return dict(status="stopped", repair="target-1")
        return result

    sim.launch = launch
    state = sim.run()
    assert state["status"] == "incomplete" and state["order"] == ["nano", "mini", "retry"]


def test_fatal_exit_stops_queue(tmp_path):
    def fatal(name, budget):
        assert name == "nano"
        raise RuntimeError("device unavailable")

    sim = Simulation(tmp_path)
    sim.launch = fatal
    with pytest.raises(RuntimeError, match="device unavailable"):
        sim.run()
    assert session.read(tmp_path / "session.json")["status"] == "stopped"


def kit(root, *, model=b"original", controller=b"same"):
    root.mkdir(parents=True)
    name = "vllm_cdna2-0.2.0-py3-none-any.whl"
    with ZipFile(root / name, "w") as wheel:
        wheel.writestr(session.PACKAGE + "session.py", Path(session.__file__).read_bytes())
        wheel.writestr(session.PACKAGE + "model.py", model)
        wheel.writestr(session.PACKAGE + "run_4k.py", controller)
    for filename in ["nano-4k.sh", "nano-4k.yaml", "nano-plan.json", "reference.json", "original.json"]:
        (root / filename).write_bytes(b"locked")
    session.save(
        root / "manifest.json", dict(wheel=name, files={p.name: session.sha(p) for p in root.iterdir()})
    )
    return session.sha(root / "manifest.json")


def test_review_and_handoff_bound_to_event_and_kit(tmp_path):
    base = tmp_path / "base"
    original = kit(base)
    replacement = kit(tmp_path / "inbox" / "kit", model=b"repaired")
    session.save(tmp_path / "session.json", dict(status="running"))
    request = tmp_path / "repair-request.json"
    session.save(request, dict(base=str(base), manifest=original, stop_epoch=9999999999))
    event = session.sha(request)
    assert session.accept(tmp_path, base, original) is None
    for sha, passed in [(event, False), ("stale", True)]:
        with pytest.raises(ValueError):
            session.approve(tmp_path, replacement, sha, passed)
    session.approve(tmp_path, replacement, event, True)
    with pytest.raises(ValueError, match="Only one"):
        session.approve(tmp_path, replacement, event, True)
    assert session.accept(tmp_path, base, original) == (tmp_path / "replacement", replacement)
    session.save(request, dict(stage="other"))
    with pytest.raises(ValueError, match="Stale"):
        session.accept(tmp_path, base, original)


def test_no_unchanged_retry_or_changed_tests(tmp_path):
    base, candidate = tmp_path / "base", tmp_path / "new"
    sha = kit(base)
    with pytest.raises(ValueError, match="implementation-only"):
        session.compare_fix(base, sha, base, sha)
    other = kit(candidate, model=b"repair", controller=b"removed gate")
    with pytest.raises(ValueError, match="implementation-only"):
        session.compare_fix(base, sha, candidate, other)
    (candidate / "reference.json").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Changed kit"):
        session.compare_fix(base, sha, candidate, other)


def test_mini_profile_parity_and_boundary():
    def trace(size):
        return dict(prompt_token_ids=[1, 2], token_ids=[3] * size, logprobs=[-1.0] * size)

    before = {k: trace(16) for k in ("decode", "left", "right")}
    prompts = mini_4k.chunk_probe.prompts()
    assert [len(p) for p in prompts] == [65, 1021, 1027, 1261, 2047, 2049, 2051]
    before.update({f"chunk-{i}": trace(1) for i in range(len(prompts))})
    after = deepcopy(before)
    assert len(mini_4k.compare(before, after)) == 10
    after["chunk-6"]["logprobs"][0] = -1.11
    with pytest.raises(ValueError, match="drift"):
        mini_4k.compare(before, after)
    after["decode"]["token_ids"].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        mini_4k.compare(before, after)
    cmd = mini_4k.serve.serve_command(mini_4k.trial("/models"))
    assert cmd[2] == "/models" and "--enforce-eager" in cmd and "--no-enable-prefix-caching" in cmd
    assert cmd[cmd.index("--max-model-len") + 1] == "4096"


def test_mini_probe_exercises_both_orders_and_chunk_group(monkeypatch, tmp_path):
    calls = []

    def greedy(prompts, max_tokens=16):
        calls.append([p[0] for p in prompts])
        return [
            dict(prompt_token_ids=p, token_ids=[p[0]] * max_tokens, logprobs=[-1.0] * max_tokens)
            for p in prompts
        ]

    serve = mini_4k.serve
    monkeypatch.setattr(serve, "serving", lambda *_: nullcontext(dict(workers=[dict(rank=0)])))
    monkeypatch.setattr(serve, "decode_consistency", lambda *_: dict(stream_match=True, generated={}))
    monkeypatch.setattr(mini_4k.parity_check, "scores", lambda _: [])
    monkeypatch.setattr(serve, "prompt_tokens", lambda text: [5 if "heron" in text else 7])
    monkeypatch.setattr(serve, "greedy_batch", greedy)
    result = mini_4k.probe("/models", tmp_path)
    assert calls[:4] == [[5], [7], [5, 7], [7, 5]]
    assert calls[-1] == list(range(151, 158))
    assert len(result) == 10 and len(session.read(tmp_path / "isolation.json")) == 11


@pytest.mark.parametrize("fatal", [False, True])
def test_host_handoff_with_simulated_receipts_only(monkeypatch, tmp_path, fatal):
    # Replace the entire process interface. No Docker, live command or approval.
    base = tmp_path / "kit"
    sha = kit(base)
    args = NS(
        kit=base,
        sha256=sha,
        nano=tmp_path / "nano",
        mini=tmp_path / "mini",
        evidence=tmp_path / "out",
        run_id="sim",
        stop_epoch=int(session.time.time()) + 8900,
    )
    for p in (args.nano, args.mini, args.evidence):
        p.mkdir()
    root = args.evidence / args.run_id
    modes = []

    def simulated(cmd, **kwargs):
        _, launcher, mode, model, folder, digest, parent, job, _ = cmd
        assert Path(launcher) == base / "nano-4k.sh"
        assert Path(model) == (args.mini if mode == "approved-mini" else args.nano)
        out = Path(parent) / job
        assert out.parent.parent == root / "jobs"
        modes.append(mode)
        out.mkdir()
        rc = 0
        if len(modes) == 1:
            rc = 1
            session.save(
                out / "status.json",
                dict(status="stopped", target_checks="pending", mtp="pending", stage="target-1"),
            )
            if not fatal:
                (out / "target-1").mkdir()
                session.save(
                    out / "target-1" / "result.json", dict(stage="rejected", arm="target-1", manifest=digest)
                )
        elif len(modes) == 2:
            event = root / "repair-request.json"
            assert session.read(event)["stage"] == "target-1"
            candidate = kit(root / "inbox" / "kit", model=b"fix")
            session.approve(root, candidate, session.sha(event), True)
            session.save(out / "result.json", dict(stage="complete"))
        else:
            assert Path(folder) == root / "replacement" and digest != sha
            session.save(out / "status.json", dict(status="complete", target_checks="passed", mtp="paired"))
        return NS(returncode=rc, poll=lambda: rc)

    monkeypatch.setattr(session, "sys", NS(platform="linux"))
    monkeypatch.setattr(session, "os", NS(geteuid=lambda: 0, replace=session.os.replace))
    monkeypatch.setattr(session, "signal", NS(signal=lambda *_: None, SIGTERM=15))
    monkeypatch.setattr(session, "subprocess", NS(Popen=simulated, STDOUT=None))
    if fatal:
        with pytest.raises(ValueError, match="Unclassified"):
            session.run(args)
        assert len(modes) == 1
    else:
        assert session.run(args) == 0
        assert modes == ["approved-run", "approved-mini", "approved-run"]
        state = session.read(root / "session.json")
        assert state["nano"]["manifest"] != state["retry"]["manifest"]
