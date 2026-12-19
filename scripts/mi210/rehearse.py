"""Process-level simulation only. No Docker, provider access or real authorisation."""

import json
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import control as c
import diagnostics
import gates as g
import reasoning
from exporter import pack, verify

from cdna2.io import read, save, sha
from cdna2.runtime import runtime

Process = get_context("fork").Process
r = Path(sys.argv[1]).resolve()
assert __debug__ and not r.is_relative_to(c.S)
r.mkdir()
inventory = read(sys.argv[2])
synthetic = Path(sys.argv[3])
assert read(synthetic / "simulation.json")["hardware_evidence"] is False


def refused(func):
    try:
        func()
    except (ValueError, FileNotFoundError, KeyError, AssertionError):
        return True
    raise AssertionError("unexpected acceptance")


refused(lambda: c.protect(r))


def test_cache_publication():
    root = r / "accounting"
    cache = root / "cache" / "triton"
    cache.mkdir(parents=True)
    evidence = root / "receipt.json"
    evidence.write_bytes(b"{}")
    kernel = cache / "kernel"
    kernel.write_bytes(b"012345")
    (cache / "link").symlink_to(kernel)
    assert c.evidence_bytes(root) == 8
    with patch.object(Path, "rglob", return_value=[cache / "renamed.tmp", root / ".partial-ab12", kernel, evidence]):
        assert c.evidence_bytes(root) == 8
    temporary = root / ".partial-still-present"
    temporary.write_bytes(b"abcd")
    assert c.evidence_bytes(root) == 12
    with patch.object(Path, "rglob", return_value=[root / "missing.json"]):
        refused(lambda: c.evidence_bytes(root))


test_cache_publication()


def test_shutdown_metadata():
    # Pure validation at a fictitious clock. Do not write an authorisation or schedule anything.
    path = r / "mini-0000000000000000"
    limits = dict(
        tag=path.name,
        id="fixture",
        name="fixture",
        host="test",
        authorised_at=1,
        authorised_end=10000,
        project_end=12000,
        work=5500,
        stop=8200,
        fallback=8800,
        archive_sha256="0" * 64,
        evidence_cap=c.G,
        transfer_cap=c.G,
    )
    proof = dict(
        id="fixture",
        name="fixture",
        host="test",
        site=c.SITE,
        plan=c.PLAN_SHA,
        boot="fixture",
        limits_sha256="fixture",
        readback_id="fixture",
        archive_sha256="0" * 64,
        read_back=True,
        graceful=True,
        independent=True,
        single_use=True,
        authorised=True,
        host_preflight=True,
        verified_at=2,
        stop_at=8800,
        access_through=9000,
    )
    with (
        patch.object(c, "sha", side_effect=lambda p: c.PLAN_SHA if p.name == "plan.json" else "fixture"),
        patch.object(c.socket, "gethostname", return_value="test"),
        patch.object(Path, "read_text", return_value="fixture"),
        patch.object(c.time, "time", return_value=3),
    ):

        def validate(cfg, receipt):
            with patch.object(c, "read", side_effect=[cfg, receipt]):
                return c.protect(path)

        assert validate(limits, proof) == limits
        for change in (
            dict(independent=False),
            dict(graceful=False),
            dict(single_use=False),
            dict(stop_at=8801),
            dict(access_through=8799),
            dict(boot="old"),
            dict(site="old"),
            dict(plan="old"),
            dict(id="other"),
            dict(read_back=False),
            dict(verified_at=0),
        ):
            refused(lambda: validate(limits, dict(proof, **change)))
        for change in (
            dict(work=5501),
            dict(stop=8201),
            dict(fallback=8801),
            dict(project_end=9999),
            dict(evidence_cap=9 * c.G),
            dict(transfer_cap=9 * c.G),
        ):
            refused(lambda: validate(dict(limits, **change), proof))


test_shutdown_metadata()


def job(name, sec, cmd, needs=()):
    return dict(name="mock-" + name, needs=list(needs), seconds=sec, argv=[sys.executable, "-c", cmd])


jobs = [
    job("failed", 2, "import time;time.sleep(.65);raise SystemExit(9)"),
    job("dependent", 2, "raise SystemExit(3)", ["mock-failed"]),
    job("overlong", 600, "raise SystemExit(5)"),
    job("timeout", 0.18, "import time; time.sleep(4)"),
    job("independent", 2, 'print("done")'),
]
deadline = time.time() + 22
watch = Process(target=c.watch, args=(r, deadline, True))
watch.start()


def wait_file(p, limit=5):
    start = time.time()
    while not p.exists():
        assert time.time() - start < limit, p
        time.sleep(0.01)


wait_file(r / "watchdog.json")
queue = Process(target=c.queue, args=(r, deadline, jobs))
queue.start()
wait_file(r / "heartbeat.json")
try:
    c.queue(r, deadline, jobs)
except SystemExit as exc:
    assert exc.code == 73
else:
    raise AssertionError("concurrent launch")
queue.join(10)
watch.join(4)
assert queue.exitcode == watch.exitcode == 0
before = {p.name: sha(p) for p in (r / "logs").iterdir()}
state = c.queue(r, deadline, jobs)
assert before == {p.name: sha(p) for p in (r / "logs").iterdir()} and len(before) == 3
assert [state[j["name"]]["state"] for j in jobs] == ["failed", "blocked", "refused", "timeout", "pass"]
assert state["mock-failed"]["code"] == 9 and state["mock-timeout"]["code"] == 124
assert not (r / "halt").exists()
test = r / "deadline"
test.mkdir()
w = Process(target=c.watch, args=(test, time.time() + 0.28, True))
w.start()
w.join(5)
assert w.exitcode == 0 and read(test / "watchdog.json")["state"] == "fired" and (test / "halt").exists()
tag = "mini-0123456789abcdef"
with patch.object(c, "local", side_effect=["a" * 64, "", ""]) as mock:
    c.cleanup(tag)
    assert (
        mock.call_count == 3
        and mock.call_args_list[0].args[-1] == "label=cdna2.parity=" + tag
        and mock.call_args_list[1].args[-1] == "a" * 64
    )
refused(lambda: c.cleanup("unowned"))
with patch.object(c, "local", return_value="a" * 64):
    refused(lambda: c.cleanup(tag))
refused(lambda: c.protection(test, deadline, True))
# Kill a simulated job by revoking its live watchdog receipt.
lost = r / "lost"
lost.mkdir()
save(lost / "watchdog.json", dict(state="armed", time=time.time() - 10, deadline=deadline, pid=1))
refused(
    lambda: c.run_job(lost, job("lost", 2, "import time;time.sleep(3)"), deadline, True, lost / "lost.log")
)
save(lost / "limits.private.json", dict(transfer_cap=100))
refused(lambda: c.reserve(lost, "in", 1))
(lost / "transfers.jsonl").touch()
assert c.reserve(lost, "in", 40) == 40 and c.reserve(lost, "out", 60) == 100
for n in (1, 0, -1):
    refused(lambda: c.reserve(lost, "out", n))
for failed in list(c.JOBS)[:-1]:
    mock = {}
    for name, j in c.JOBS.items():
        result = c.disposition(j, mock, 0, 99000, 90)
        mock[name] = dict(state=("failed" if name == failed else "pass") if result == "ready" else result)
    assert mock["graph"]["state"] == "blocked"
    if failed not in c.DRAFT:
        assert mock["smoke"]["state"] == mock["eager"]["state"] == "blocked"
    if failed in ("model-eager", "trace-eager-check"):
        assert mock["model-decode-graph"]["state"] == "pass"

# The short queue does no further device work if either original reply fails.
short = reasoning.profile(**reasoning.SHORT)
candidate = reasoning.profile(**reasoning.CANDIDATE)
assert candidate.keys() == short.keys()
assert g.digest(list(candidate.values())) != g.digest(list(short.values()))
for name, job in short.items():
    if name in ("reasoning", "model-eager", "model-decode-graph"):
        argv = job["argv"]
        assert candidate[name] == dict(job, argv=[*argv[:2], "--mini-response-policy", "reserve64", *argv[2:]])
    else:
        assert candidate[name] == job
refused(lambda: reasoning.profile(**dict(reasoning.CANDIDATE, budgets=False)))
refused(lambda: reasoning.profile(**dict(reasoning.CANDIDATE, response_policy="unknown")))
proof = reasoning.profile(**reasoning.PROOF)
assert g.digest(list(proof.values())) != g.digest(list(candidate.values()))
assert list(proof) == list(candidate)
for name, job in candidate.items():
    expected = [*job["argv"], "--proof-v2"] if name in ("smoke", "eager", "graph") else job["argv"]
    assert proof[name] == dict(job, argv=expected)
refused(lambda: reasoning.profile(**dict(reasoning.PROOF, response_policy=None)))
refused(lambda: reasoning.profile(**dict(reasoning.PROOF, draft_proof=True)))
refused(lambda: reasoning.profile(**dict(reasoning.PROOF, draft_proof=3)))
assert list(short) == ["runtime_cpu", "register", "reasoning", *list(c.JOBS)[2:]]
assert short["reasoning"]["argv"][-1] == "--thinking-budgets"
for name, job in list(short.items())[3:]:
    assert job == dict(c.JOBS[name], needs=c.JOBS[name]["needs"] + ["reasoning"])
    status = {k: dict(state="pass") for k in job["needs"]}
    status["reasoning"]["state"] = "failed"
    assert c.disposition(job, status, 0, 99000, 90) == "blocked"

# The extended plan exports the same budget probe early, while independent
# component and model checks remain eligible even if the originals fail.
extended = diagnostics.profile(reasoning.BASE, short["reasoning"], True)
assert extended["reasoning"]["argv"] == short["reasoning"]["argv"]
decisions = {}
for name, job in extended.items():
    outcome = c.disposition(job, decisions, 0, 99000, 90)
    if outcome == "ready":
        outcome = "failed" if name == "reasoning" else "pass"
    decisions[name] = dict(state=outcome)
assert len(decisions) == 23 and decisions["reasoning"]["state"] == "failed"
assert {n for n, v in decisions.items() if v["state"] == "blocked"} == set(c.DRAFT)
assert sum(v["state"] == "pass" for v in decisions.values()) == 19


def xml(name, cases):
    suite = ET.Element("testsuite", tests=str(len(cases)), skipped="0", errors="0", failures="0")
    for group, item in cases:
        ET.SubElement(suite, "testcase", classname=group, name=item)
    dest = r / (name + ".xml")
    ids = []
    for group, item in cases:
        parts = group.split(".")
        ids.append("::".join(["/".join(parts[:4]) + ".py", *parts[4:], item]))
    save(dest.with_suffix(".collection.json"), ids)
    ET.ElementTree(suite).write(dest)
    assert g.junit(dest, name) == len(cases)
    return suite, dest


assert set(inventory) == set(g.CASES) - {"witness"}
for name, items in inventory.items():
    xml(name, items)
witness = [
    [
        "tests.tiers.architecture.test_attention",
        f"test_mini_attention_rows[{n}-{size}-indices{i}-{local}-{page}]",
    ]
    for page in (16, 64)
    for i, (n, size, local) in enumerate(
        ((144, 144, False), (832, 1, True), (833, 1, True), (2049, 17, True), (2049, 17, False))
    )
]
suite, _ = xml("witness", witness)
for fault in ("skipped", "failure", "missing"):
    x = ET.fromstring(ET.tostring(suite))
    if fault == "missing":
        x.remove(x[-1])
        x.set("tests", "9")
    else:
        ET.SubElement(x[-1], fault)
    file = test / (fault + ".xml")
    ET.ElementTree(x).write(file)
    save(file.with_suffix(".collection.json"), read(r / "witness.collection.json"))
    refused(lambda: g.junit(file, "witness"))
refused(lambda: g.worker(test, "eager"))
save(test / "worker-0.json", dict(rank=1, rocr="0"))
save(test / "dispatch.json", dict(workers=[read(test / "worker-0.json")]))
refused(lambda: g.worker(test, "eager"))
probe = dict(
    vllm=runtime()["vllm"] + "+synthetic",
    models=g.ARCHITECTURES,
    quantization=g.METHOD,
    parsed_profiles=[
        dict(mode=m, prefix_cache=b, method=d)
        for m, b, d in (
            ("eager", False, "none"),
            ("eager", True, "none"),
            ("decode-graph", False, "none"),
            ("eager", False, "dspark"),
            ("decode-graph", False, "dspark"),
        )
    ],
)
assert g.check("register", r, [], runtime()["vllm"] + "\n" + json.dumps(probe, indent=2))["vllm"] == probe["vllm"]
refused(lambda: g.check("register", r, [], "no registration"))
refused(lambda: g.check("register", r, [], json.dumps(dict(probe, quantization="wrong"))))
with patch.multiple(g, SITE="synthetic", MTP={}):
    for name in c.DRAFT:
        order = [("none", 0), ("dspark", 0), ("dspark", 1), ("none", 1)]
        log = "\n".join(f"Starting {m} for prompt {i}" for m, i in order[: 2 if name == "smoke" else 4])
        result = g.check(name, synthetic, [], log)
        assert (result["paired_ratio"] is None) == (name == "smoke")
        refused(lambda: g.check(name, synthetic, [], log.splitlines()[0]))
for choice in ("named", "auto", "required", "none"):
    count = int(choice != "none")
    finish = g.mini_frames.expected_finish(choice, count)
    fn = {"name": "get_helium_symbol", "arguments": "{}"}
    message = {"tool_calls": [{"type": "function", "function": fn}]} if count else {"content": "He"}
    # The host sees opaque payload IDs. The separate tokenizer test checks the actual frames.
    ids = [200001, 200049 if count else 200004, 72, 200010, 200006]
    raw = {"choices": [dict(message=message, finish_reason=finish, token_ids=ids)]}
    save(test / f"choice-{choice}.json", raw)
    receipt = dict(
        choice=choice,
        count=count,
        finish=finish,
        raw_finish=finish,
        contract=g.mini_frames.CONTRACT,
        name=fn["name"] if count else None,
    )
    save(
        test / f"choice-{choice}-frames.json",
        dict(g.mini_frames.summary(raw), contract=receipt["contract"]),
    )
    g.validate_choice(test, choice, receipt)
    refused(lambda: g.validate_choice(test, choice, dict(receipt, finish="length")))
secret = "CANARY-DO-NOT-EXPORT"
private = r / secret
private.mkdir()
save(
    private / "receipt.json",
    {secret: secret, "content": secret, "token_ids": [147258369], "reasoning": secret, "start_id": secret},
)
save(private / "recall-private.json", {"message": secret})
for name in [
    "split-differences.json",
    "split5-differences.json",
    "parity.json",
    "draft-execution.json",
    "draft-verification.json",
    "draft-calls.jsonl",
]:
    save(r / name, dict(prompt=secret, password=secret, visible=secret, matched=False, position=2))
    if name.endswith(".jsonl"):
        (r / name).write_text(json.dumps(read(r / name)) + "\n")
for name in ["model.safetensors", "trace.pt", "private.log", "raw.json", "trace.jsonl", "secret.txt"]:
    (r / name).write_text(secret)
dest = r / "exports/rehearsal.zip"
receipt = pack(r, dest)
with zipfile.ZipFile(dest) as z:
    data = {n: z.read(n) for n in z.namelist()}
    assert not json.loads(data["index.json"])["malformed_or_large"]
    frames = [json.loads(v) for n, v in data.items() if n.endswith("-frames.json")]
    assert len(frames) == 4 and all(x["contract"] == g.mini_frames.CONTRACT for x in frames)
    assert sorted(x["raw_finish"] for x in frames) == ["stop", "stop", "tool_calls", "tool_calls"]
    assert not any(secret in n or secret.encode() in v or b"147258369" in v for n, v in data.items())
    assert json.loads(data["status.json"]) == {}  # Unknown job names are filtered.
    assert all(
        n in data
        for n in (
            "parity.json",
            "split5-differences.json",
            "draft-verification.json",
            "draft-calls.jsonl",
            "witness.xml.summary.json",
            "telemetry.jsonl",
        )
    )
tampered = r / "exports/tampered.zip"
with zipfile.ZipFile(tampered, "x") as z:
    for n, b in data.items():
        z.writestr(n, b + b" " if n == "status.json" else b)
tampered.with_suffix(".zip.sha256").write_text(sha(tampered) + "  " + tampered.name)
refused(lambda: verify(tampered))
summary = dict(
    simulation=True,
    invalid_shutdown_records_rejected=17,
    provider_access=False,
    missing_protection_refused=True,
    duplicate_exit=73,
    duplicate_launches=0,
    outcomes={k: [v["state"], v.get("code")] for k, v in state.items()},
    watchdog_fired=True,
    telemetry=len(c.rows(r / "telemetry.jsonl")),
    docker_cleanup="label and exact ownership mocked",
    failures_block_graph=16,
    short_reasoning_blocks_remaining=len(short) - 3,
    extended_reasoning_blocks=sorted(c.DRAFT),
    transfer_cap_checked=True,
    stale_watchdog_aborted=True,
    registration_checked=True,
    draft_receipts_checked=True,
    choices_checked=4,
    missing_and_wrong_worker_rejected=True,
    skipped_failed_incomplete_rejected=True,
    export=receipt,
    redaction=True,
    changed_member_rejected=True,
)
save(r / "summary.json", summary)
print(json.dumps(summary))
