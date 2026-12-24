"""Exercise the overnight controller without Slurm, credentials, network, or a GPU."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import pr_night as night

HEAD = "a" * 40
FILE = night.PROBES["boundary"].source
DIAGNOSTIC = dict(filename="scripts/mi210_nano_diagnostics.py", status="added")


def draft(sha=HEAD):
    return dict(
        id=543,
        number=7,
        draft=True,
        state="open",
        title="Boundary",
        body="Check",
        assignees=[dict(login="tester")],
        user=dict(login="tester"),
        head=dict(repo=dict(full_name=night.REPO), ref="feat/example", sha=sha),
    )


@pytest.fixture
def updates(monkeypatch):
    sent = []

    def patch(route, data, *, method):
        assert method == "PATCH" and route == f"repos/{night.REPO}/issues/comments/543"
        sent.append(data["body"])
        return dict(id=543, body=data["body"])

    monkeypatch.setattr(night, "github", patch)
    return sent


@pytest.fixture
def campaign(tmp_path):
    options = SimpleNamespace(
        authored=False,
        pr=None,
        no_repair=False,
        partition=night.AUTO,
        probe=None,
        attempts=3,
        max_jobs=4,
        goal="Check the assigned drafts",
    )
    return night.Campaign(tmp_path, options, "tester")


def test_select():
    assert night.selected(draft(), "tester")
    assert not night.selected(draft(), "other")
    pr = draft()
    pr["assignees"] = [dict(login="another-owner")]
    assert not night.selected(pr, "tester", True)
    assert night.selected(pr, "another-owner", True)
    pr["assignees"] = []
    assert not night.selected(pr, "tester")
    assert night.selected(pr, "tester", True)
    for patch in [dict(state="closed"), dict(draft=False)]:
        assert not night.selected(draft() | patch, "tester")
    for patch in [dict(repo=None), dict(ref="main"), dict(repo=dict(full_name="other/fork")), dict(sha="x")]:
        pr = draft()
        pr["head"].update(patch)
        assert not night.selected(pr, "tester")


def test_gate_marks_missing_weights():
    assert night.probe_plan(draft(), [dict(filename="ROADMAP.md")]) == ((), "no device changes")
    assert set(night.probe_plan(draft(), [dict(filename=FILE)])[0]) == set(night.PROBES) - {"sampler"}
    mixed = draft() | {"body": "Run this with a sealed kit"}
    for files in (
        [dict(filename=FILE)],
        [DIAGNOSTIC | dict(status="removed")],
        [DIAGNOSTIC, dict(filename="tests/model/test_weights.py")],
        [DIAGNOSTIC | dict(filename="other/" + DIAGNOSTIC["filename"]), dict(filename="src/model.py")],
    ):
        allowed, reason = night.probe_plan(mixed, files)
        assert not allowed and "blocked" in reason
    assert not night.probe_plan(mixed, [DIAGNOSTIC] * 100)[0]


def test_mixed_preview_rejects_generic_probe(monkeypatch):
    mixed = draft() | {"title": "Requires weights"}
    monkeypatch.setattr(night, "queue", lambda *args: iter([mixed]))
    monkeypatch.setattr(night, "api", lambda route: [DIAGNOSTIC])
    with pytest.raises(night.Stop, match="synthetic graph and prefill only"):
        night.dry_run("tester", SimpleNamespace(pr=7, probe="device"))


def test_mixed_draft_enforces_synthetic_scope(campaign, monkeypatch, sources):
    mixed = draft() | {"body": "Check a sealed kit and independent diagnostics"}
    submitted = []
    answers = iter(("graph", "prefill", "gpu"))

    def checkout(pr, repo):
        for _, _, name in night.PROBES.values():
            (repo / name).parent.mkdir(parents=True, exist_ok=True)
            (repo / name).touch()

    def decide(context):
        assert context["available"] == ["graph", "prefill"]
        assert "Full model blocked" in context["scope"]
        return dict(action="run", probe=next(answers))

    def submit(pr, probe, path, partition):
        submitted.append(probe)
        return dict(passed=True, probe=probe)

    monkeypatch.setattr(night, "api", lambda route: [DIAGNOSTIC] if "/files" in route else [])
    monkeypatch.setattr(night, "checkout", checkout)
    monkeypatch.setattr(night, "decision", decide)
    monkeypatch.setattr(campaign, "submit", submit)
    with pytest.raises(ValueError, match="Unsupported probe"):
        campaign.process(mixed)
    assert submitted == ["graph", "prefill"]


def test_bounds_and_secrets(tmp_path):
    args = night.slurm_args(tmp_path, "test", "boundary")
    assert {
        "--partition=MI210,MI250",
        "--time=15",
        "--gres=gpu:1",
        "--export=PATH,HOME",
        "--no-requeue",
    } <= set(args)
    assert not any(a.startswith("--deadline") for a in args)
    assert args[-1] == "boundary"
    assert not set(night.ENV).intersection({"OPENAI_API_KEY", "GH_TOKEN", "GITHUB_TOKEN"})
    assert night.clean("test@example.com 192.0.2.1") == "<private> <private>"
    assert "github_pat_" not in night.clean("github_pat_" + "x" * 20)


@pytest.mark.parametrize("probe", night.PROBES)
def test_slurm_resources(tmp_path, probe):
    for partition in ("MI210", "MI250", "MI210,MI250"):
        if probe == "gpu" and partition == "MI250":
            with pytest.raises(ValueError, match="MI210 registration"):
                night.slurm_args(tmp_path, "test", probe, partition)
            continue
        args = night.slurm_args(tmp_path, "test", probe, partition)
        target = "MI210" if probe == "gpu" else partition
        assert [a for a in args if a.startswith("--partition")] == [f"--partition={target}"]
        count = 2 if probe == "tp2" else 1
        assert [a for a in args if a.startswith("--gres")] == [f"--gres=gpu:{count}"]
        assert "--nodes=1" in args and "--exclusive" not in args
        assert args[-1] == probe
    with pytest.raises(ValueError, match="partition"):
        night.slurm_args(tmp_path, "test", probe, "MI210,MI300X")


def test_sampler_revalidation(campaign, monkeypatch, sources):
    files = [dict(filename="scripts/mini_sampler.py", status="added")]
    assert night.probe_plan(draft() | dict(body="requires weights"), files)[0] == ("sampler",)
    campaign.opts.probe = "sampler"
    campaign.opts.no_repair = True
    calls = []

    def checkout(pr, repo):
        (repo / "tests/gpu").mkdir(parents=True)
        (repo / "tests/gpu/test_mini_sampling.py").touch()
        assert not night.available(repo, "sampler")
        (repo / "tests/gpu/test_dspark.py").touch()

    def submit(pr, probe, path, partition):
        calls.append(probe)
        return dict(passed=True, probe=probe)

    monkeypatch.setattr(night, "checkout", checkout)
    monkeypatch.setattr(night, "api", lambda route: files if "/files" in route else [])
    monkeypatch.setattr(night, "decision", lambda context: pytest.fail("unexpected inference"))
    monkeypatch.setattr(campaign, "submit", submit)
    campaign.process(draft())
    assert calls == ["sampler"]


def test_evidence_belongs_to_head_and_hardware(tmp_path):
    result = dict(passed=True, state="COMPLETED", exit="0:0", partition="MI210")
    summary = night.result_summary("graph", "123", result, tmp_path)
    comment = dict(user=dict(login="tester"), body=f"Planned graph check at {HEAD} (MI210)\n\n{summary}")
    probes = ["graph", "prefill"]
    assert night.current_passes([comment], "tester", HEAD, probes, night.AUTO) == ["graph"]
    assert not night.current_passes([comment], "tester", "b" * 40, probes, night.AUTO)
    assert not night.current_passes([comment], "other", HEAD, probes, night.AUTO)
    assert not night.current_passes([comment], "tester", HEAD, probes, "MI250")


def test_tp2_requires_selected_tp_case(tmp_path):
    tiny = tmp_path / night.PROBES["tp2"].source
    tiny.parent.mkdir(parents=True)
    tiny.write_text("def test_other(): pass")
    assert not night.available(tmp_path, "tp2")
    tiny.write_text(
        "def test_tiny_looped_model_selected_tp_generates(pytestconfig):\n"
        '    model(tensor_parallel_size=pytestconfig.getoption("--tp"))\n'
    )
    assert night.available(tmp_path, "tp2")
    assert "--tp 2 tests/gpu/test_tiny_model.py::test_tiny_looped_model_selected_tp_generates" in (
        night.WORKER.read_text()
    )


def test_login_affinity(monkeypatch):
    calls = []
    monkeypatch.setattr(night.os, "sched_getaffinity", lambda pid: {4, 7}, raising=False)
    monkeypatch.setattr(night.os, "sched_setaffinity", lambda pid, mask: calls.append(mask), raising=False)
    monkeypatch.setattr(night.os, "nice", calls.append, raising=False)
    night.serial_login()
    assert calls[0] in ({4}, {7}) and calls[1] > 0


def test_long_queue_does_not_cancel_job(campaign, monkeypatch):
    elapsed = 0

    def wait(seconds):
        nonlocal elapsed
        elapsed += 36 * 3600

    def fake(*args, **kw):
        if args[0] == "squeue":
            return "321" if not elapsed else ""
        if args[0] == "sacct":
            return "321|COMPLETED|0:0|MI210"
        pytest.fail(args[0])

    monkeypatch.setattr(night, "run", fake)
    monkeypatch.setattr(night.time, "time", lambda: elapsed)
    monkeypatch.setattr(night.time, "sleep", wait)
    (campaign.folder / "slurm.log").write_text(
        f"commit {HEAD} on MI210 job 321\nPR_NIGHT_STARTED boundary\nPR_NIGHT_PASS boundary {HEAD}"
    )
    assert campaign.track(7, HEAD, "boundary", campaign.folder, "night-test", lambda: "321", night.AUTO)[
        "passed"
    ]
    assert elapsed == 36 * 3600


def test_moved(campaign, monkeypatch):
    monkeypatch.setattr(night, "api", lambda route: draft("b" * 40))
    with pytest.raises(ValueError, match="changed"):
        campaign.submit(draft(), "boundary", campaign.folder)
    assert campaign.jobs == 0


@pytest.mark.parametrize(
    "state,code,marker,passed",
    [
        ("FAILED", "1:0", True, False),
        ("COMPLETED", "0:0", False, False),
        ("COMPLETED", "0:0", True, True),
        ("COMPLETED", "0:9", True, False),
    ],
)
def test_accounting(campaign, monkeypatch, state, code, marker, passed, updates):
    calls = []

    def fake(*args, **kw):
        calls.append(args[0])
        return {"sbatch": "321;site", "squeue": "", "sacct": f"321|{state}|{code}|MI250"}[args[0]]

    def api(route, data=None):
        if data:
            assert HEAD in data["body"]
            calls.append("comment")
        return draft()

    monkeypatch.setattr(night, "run", fake)
    monkeypatch.setattr(night, "api", api)
    if marker:
        (campaign.folder / "slurm.log").write_text(
            f"commit {HEAD} on MI250 job 321\n"
            f"{'1' * 64}  runtime.sif\n{'2' * 64}  /tmp/dist/vllm_cdna2-0.2.0-py3-none-any.whl\n"
            f"PR_NIGHT_STARTED boundary\nprivate detail\nPR_NIGHT_PASS boundary {HEAD}"
        )
    assert campaign.submit(draft(), "boundary", campaign.folder)["passed"] == passed
    assert calls == ["comment", "sbatch", "squeue", "sacct"]
    assert len(updates) == 1
    body = updates[0]
    assert HEAD in body and "· MI250 ·" in body and "321" in body and state in body and code in body
    assert ("**Passed**" in body) == passed
    assert ("AB and BA" in body) == passed
    assert "private detail" not in body and "/tmp/" not in body
    if marker:
        assert "1" * 64 in body and "2" * 64 in body
    assert not (campaign.folder / "github-result.json").exists()
    assert not (campaign.folder / "active.json").exists()


def test_pending_cancel(campaign, monkeypatch, updates):
    calls = []

    def fake(*args, **kw):
        calls.append(args)
        if args[0] == "sbatch":
            (campaign.folder / "stop").touch()
        if args[0] == "sacct":
            return "123|CANCELLED by 45678|0:0|MI210,MI250"
        return "" if args[0] == "squeue" else "123"

    monkeypatch.setattr(night, "run", fake)
    monkeypatch.setattr(night, "api", lambda *a: draft())
    with pytest.raises(night.Stop):
        campaign.submit(draft(), "boundary", campaign.folder)
    assert [c[0] for c in calls] == ["sbatch", "scancel", "squeue", "sacct"]
    assert "--job-name=" + calls[1][-1] in calls[0]
    assert "--user" in calls[1] and "--name" in calls[1]
    assert len(updates) == 1 and "**Cancelled**" in updates[0] and "45678" not in updates[0]
    assert not (campaign.folder / "active.json").exists()


def test_open_code(monkeypatch, tmp_path):
    monkeypatch.setattr(night, "ROOT", tmp_path)
    monkeypatch.setattr(night, "key", lambda name: "example" if name == "openai" else pytest.fail())

    def fake(*args, **kwargs):
        assert night.MODEL in args and "--standalone" in args and "--auto" not in args
        assert "Check parity" in kwargs["stdin"]
        assert "GITHUB_TOKEN" not in kwargs["env"]
        assert json.loads((kwargs["cwd"] / "opencode.json").read_text())["permissions"][0]["effect"] == "deny"
        return json.dumps({"type": "text", "part": {"text": '{"action":"run","probe":"boundary"}'}})

    monkeypatch.setattr(night, "run", fake)
    assert night.decision({"goal": "Check parity"})["probe"] == "boundary"


def test_repair_guard(tmp_path):
    item = tmp_path / FILE
    item.parent.mkdir(parents=True)
    item.write_text("x = 1\nx = 1\n")
    for action in [dict(path=FILE, old="x", new="y"), dict(path="../test.py", old="a", new="b")]:
        with pytest.raises(ValueError):
            night.repair(tmp_path, [FILE], action)
    item.write_text("x = 1\n")
    with pytest.raises(ValueError):
        night.repair(tmp_path, [], dict(path=FILE, old="x", new="y"))
    for new in ("2\n" * 13, "2" * 1001):
        with pytest.raises(ValueError, match="Large edit"):
            night.repair(tmp_path, [FILE], dict(path=FILE, old="1", new=new))


@pytest.fixture
def sources(monkeypatch):
    sources = {}

    if sys.platform == "win32":
        # The Linux worker consumes a directory link. Simulate that one OS
        # call on Windows hosts without the symlink creation privilege.
        def link(path, target, *, target_is_directory):
            assert path.name == "source" and target_is_directory and target.is_dir()
            sources[path] = target

        monkeypatch.setattr(Path, "symlink_to", link)
    return sources


def test_retry_after_verified_publication(campaign, monkeypatch, sources):
    monkeypatch.setattr(night, "ROOT", campaign.folder)
    events = []
    next_sha = "b" * 40
    repo_heads = {}

    def checkout(pr, repo):
        repo_heads[pr["head"]["sha"]] = repo.resolve()
        item = repo / FILE
        item.parent.mkdir(parents=True)
        item.write_text("x = 1\n" if pr["head"]["sha"] == HEAD else "x = 2\n")

    def submit(pr, probe, path, partition):
        assert partition == ("MI210" if pr["head"]["sha"] == next_sha else None)
        link = path / "source"
        assert sources.get(link, link.resolve()) == repo_heads[pr["head"]["sha"]]
        assert (path / "commit").read_text().strip() == pr["head"]["sha"]
        events.append((probe, pr["head"]["sha"]))
        return dict(
            passed=pr["head"]["sha"] == next_sha, state="FAILED", ran=True, probe=probe, partition="MI210"
        )

    def api(route):
        if "/files" in route:
            return [dict(filename=FILE)]
        if "/comments" in route:
            return []
        return draft(next_sha if "commit" in events else HEAD)

    def graphql(route, data):
        assert route == "graphql" and data["variables"]["input"]["expectedHeadOid"] == HEAD
        events.append("commit")
        return {"data": {"createCommitOnBranch": {"commit": {"oid": next_sha}}}}

    answers = iter(
        [
            dict(action="run", probe="boundary"),
            dict(action="fix", path=FILE, old="1", new="2"),
            dict(action="finish"),
        ]
    )
    monkeypatch.setattr(night, "checkout", checkout)
    monkeypatch.setattr(night, "decision", lambda context: next(answers))
    monkeypatch.setattr(night, "api", api)
    monkeypatch.setattr(night, "github", graphql)
    monkeypatch.setattr(night, "run", lambda *a, **k: events.append(a[2]))
    monkeypatch.setattr(campaign, "submit", submit)
    campaign.process(draft())
    assert events == [("boundary", HEAD), "cpu", "commit", ("boundary", next_sha)]


@pytest.mark.parametrize(
    "path",
    [
        r"C:\Users\Example Owner\repo\test.py",
        "c:/Users/Example Owner/repo/test.py",
        "/Users/Example Owner/repo/test.py",
        "/home/Example Owner/repo/test.py",
    ],
)
def test_home_component_with_spaces(path):
    assert night.clean(f"at {path}\nnext line") == "at <home>\nnext line"


@pytest.mark.parametrize(
    "before,after,expected",
    [
        ("", "", (False, False)),
        ("", f"PR_NIGHT_PASS boundary {HEAD}", (False, False)),
        ("PR_NIGHT_STARTED boundary-extra", f"PR_NIGHT_PASS boundary {HEAD}", (False, False)),
        ("PR_NIGHT_STARTED boundary", "traceback", (True, False)),
        ("PR_NIGHT_STARTED boundary", f"PR_NIGHT_PASS boundary {HEAD}x", (True, False)),
        ("PR_NIGHT_STARTED boundary", f"PR_NIGHT_PASS boundary {'b' * 40}", (True, False)),
        ("PR_NIGHT_STARTED boundary", "x" * 512 + f"PR_NIGHT_PASS boundary {HEAD}", (True, False)),
        ("PR_NIGHT_STARTED boundary", f"PR_NIGHT_PASS boundary {HEAD}", (True, True)),
    ],
)
def test_log_markers_independent_of_tail(tmp_path, before, after, expected):
    p = tmp_path / "slurm.log"
    assert night.probe_evidence(p, "boundary", HEAD) == (False, False)
    p.write_text(before + "\n" + "x" * 20000 + "\n" + after + "\n")
    assert "PR_NIGHT_STARTED" not in night.tail(p)
    assert night.probe_evidence(p, "boundary", HEAD) == expected


@pytest.mark.parametrize("state", ["busy", "unknown", "delayed", "ambiguous"])
def test_cancel_confirmation(campaign, monkeypatch, state, updates):
    pending = []

    def fake(*args, **kw):
        if args[0] == "sbatch":
            (campaign.folder / "stop").touch()
            return "ambiguous" if state == "ambiguous" else "321"
        if args[0] == "scancel":
            return ""
        assert args[0] == "squeue" and "--name" in args
        pending.append(args)
        if state == "unknown":
            raise ValueError("Queue unavailable")
        return "" if state == "delayed" and len(pending) == 2 else "321"

    monkeypatch.setattr(night.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(night, "account", lambda job: ("UNKNOWN", "", None))
    monkeypatch.setattr(night, "run", fake)
    monkeypatch.setattr(night, "api", lambda *args: draft())
    with pytest.raises(night.Stop, match="Stopped" if state == "delayed" else "Verify cleanup"):
        campaign.submit(draft(), "boundary", campaign.folder)
    assert (campaign.folder / "active.json").exists() == (state != "delayed")
    assert len(updates) == 1 and "Not verified" in updates[0] and "ambiguous" not in updates[0]


@pytest.mark.parametrize("recover", [False, True])
def test_result_delivery_failure_does_not_resubmit(campaign, monkeypatch, recover):
    commands = []
    delivery = []

    def run(*args, **kwargs):
        commands.append(args[0])
        return {"sbatch": "123", "squeue": "", "sacct": "123|TIMEOUT|0:9|MI210"}[args[0]]

    def patch(route, data, *, method):
        delivery.append((route, data, method))
        if not recover or len(delivery) == 1:
            raise OSError("private provider detail")
        return dict(id=543, body=data["body"])

    monkeypatch.setattr(night, "github", patch)
    monkeypatch.setattr(night, "api", lambda *args: draft())
    monkeypatch.setattr(night, "run", run)
    monkeypatch.setattr(night.time, "sleep", lambda seconds: None)
    result = campaign.submit(draft(), "boundary", campaign.folder)
    assert not result["passed"] and result["state"] == "TIMEOUT"
    assert commands == ["sbatch", "squeue", "sacct"]
    assert len(delivery) == 2 and delivery[0] == delivery[1]
    pending = campaign.folder / "github-result.json"
    assert pending.exists() != recover
    if not recover:
        assert json.loads(pending.read_text()) == dict(comment=543, body=delivery[0][1]["body"])
    report = (campaign.folder / "report.txt").read_text()
    assert ("delivery unconfirmed" in report) != recover
    assert "private provider detail" not in report
