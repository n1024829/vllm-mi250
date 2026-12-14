"""Rehearse a verified native inventory on Linux. Never call the live queue or Docker."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import native
import reasoning as r
from cdna2 import serve
from cdna2.io import digest, read, rows, save, sha
from cdna2.runtime import runtime
from scripts import dspark_fake as fake, dspark_pair as pair
from scripts.dspark_pair import require
from scripts.mi210 import decode_profile, fake_decode


def refused(fn):
    try:
        fn()
    except (FileNotFoundError, KeyError, ValueError):
        return
    raise AssertionError("Unexpected acceptance")


def launcher(run, job):
    # Supply only the tools the launcher needs, with a recorder in place
    # of Docker. No real container runtime is reachable through this PATH.
    binary = run / "bin"
    profiling = "decode_profile" in job
    paths = {key: str(run / key) for key in ("home", "mini", "mtp")}
    paths["evidence_cap"] = 8 * 2**30
    with patch.object(r.c, "protect", return_value=paths), patch.object(r.c.dspark, "verify_draft", return_value=r.g.MTP):
        env = r.c.environment(run, job)
    env["PATH"] = str(binary)
    cmd = job["argv"]
    flag = "--decode-profile" if profiling else "--native-study"
    require(cmd[:3] == ["bash", "scripts/rocm-python.sh", flag], "unexpected launcher")
    command = subprocess.run(cmd, cwd=r.g.S, env=env, check=True, capture_output=True, text=True)
    args = command.stdout.splitlines()
    require(args[:2] == [r.g.SITE, "run"] and args[-len(cmd[3:])-1:] == [runtime()["stock_image"], *cmd[3:]]
            and "--pull never --network none" in " ".join(args)
            and "PYTHONPATH=/workspace:/workspace/tests:/opt/cdna2" in args
            and "ROCR_VISIBLE_DEVICES=0" in args and "VLLM_PLUGINS=cdna2" in args, "launcher drift")
    results = run / "results"
    mounts = {args[i+1] for i, arg in enumerate(args) if arg == "--mount"}
    if profiling:
        draft = job["decode_profile"]["method"] == "dspark"
        require(f"type=bind,src={results / job['name']},dst=/capture" in mounts
                and f"type=bind,src={run}/mini,dst=/model,readonly" in mounts
                and (f"type=bind,src={run}/mtp,dst=/mtp,readonly" in mounts) is draft
                and not any("dst=" + d in m for m in mounts for d in ("/results", "/native", "/kernel-cache")),
                "profile isolation")
        return
    spec = job["native"]
    folder = results / spec["folder"]
    for path, dest in ((run / "inputs.private.json", "/native-inputs.json"), (results, "/results"),
                       (run / "mini", "/model"), (run / "mtp", "/mtp"), (r.g.S / "scripts", "/workspace/scripts")):
        require(f"type=bind,src={path},dst={dest},readonly" in mounts, "missing read-only mount")
    require(f"type=bind,src={folder},dst=/native" in mounts, "wrong output")
    if spec["mode"] == "decode-graph":
        require(f"type=bind,src={folder}/eager,dst=/native/eager,readonly" in mounts, "unprotected eager")


def profile_capture(base, name, method, state, plan, output):
    root = base / name
    trial = fake_decode.simulate(root, method)
    engine = root / "engine"
    reference = rows(engine / "requests.jsonl")[0]
    report = decode_profile.analyse(engine, trial, reference)
    refused(lambda: r.c.check(name, base, set(), ""))
    result = root / "result.json"
    save(result, dict(report, source="synthetic"))
    detail = dict(method=method, report_sha256=sha(result), native_plan=plan["native_plan"])
    state[name] = dict(state="pass", code=0, detail=detail)
    save(base / "status.json", {k: v for k, v in state.items() if k in r.exporter.NATIVE or k in native.PROFILES})
    dest = output / (name + ".zip")
    receipt = r.exporter.pack(base, dest)
    require(receipt == r.exporter.verify(dest), "profile export verification")
    with ZipFile(dest) as z:
        require(json.loads(z.read(name + "/result.json")) == read(result)
                and not any("engine/" in n or ".pt.trace" in n for n in z.namelist()), "profile redaction")
    print(name, report["target_replays"], "synthetic target replays", flush=True)
    return receipt


def simulate(plan, path, run, output):
    cases = native.inputs(path, r.g.S / "configs/dspark-workloads.json")
    shutil.copyfile(path, run / "inputs.private.json")
    for key in ("bin", "results", "cache", "mini", "mtp", "home"):
        (run / key).mkdir()
    binary = run / "bin"
    for tool in ("bash", "realpath", "dirname", "mkdir"):
        (binary / tool).symlink_to("/usr/bin/" + tool)
    (binary / "python3").symlink_to(sys.executable)
    recorder = binary / "docker"
    recorder.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
    recorder.chmod(0o700)
    refused(lambda: r.c.protect(run))
    jobs = native.install(r, plan)
    fixed = r.profile(**r.PROOF)
    require(not plan["execution_authorized"] and len(jobs) == 28 and list(jobs.values())[:18] == list(fixed.values()),
            "fixed controls changed")
    state, details, receipts, profiles = {}, [], {}, {}
    base = run / "results"
    for name, job in jobs.items():
        require(r.c.disposition(job, state, 0, job["seconds"] + 91, 90) == "ready"
                and r.c.disposition(job, state, 0, job["seconds"] + 90, 90) == "refused", "deadline")
        for dep in job["needs"]:
            require(r.c.disposition(job, dict(state, **{dep: {"state": "failed"}}), 0, 99000, 90) == "blocked",
                    "dependency bypass")
        # Fixed gates are tested separately by rehearse.py. These placeholders
        # are only for disposition. Do not construct device admission receipts.
        if name in fixed:
            state[name] = dict(state="pass")
            continue
        launcher(run, job)
        if name in native.PROFILES:
            require(job["needs"] == list(fixed), "profile must be independent of other diagnostics")
            profiles[name] = profile_capture(base, name, native.PROFILES[name], state, plan, output)
            continue
        spec = job["native"]
        folder = base / spec["folder"]
        root = folder / spec["mode"]
        trial = fake.plan(folder, spec["mode"], cases, spec["concurrency"], spec["repeats"])
        with (patch("subprocess.Popen", side_effect=AssertionError("No subprocess")),
              patch("socket.socket", side_effect=AssertionError("No network")),
              patch.object(serve, "serving", side_effect=AssertionError("No server"))):
            pair.run(root, trial, fake.Fake())
            refused(lambda: r.c.check(name, base, set(), ""))
            detail = native.check_study(root, spec, details)
        details.append(detail)
        state[name] = dict(state="pass", code=0, detail=dict(detail, native_plan=plan["native_plan"]))
        save(base / "status.json", {k: v for k, v in state.items() if k not in fixed})
        dest = output / (name + ".zip")
        receipts[name] = r.exporter.pack(base, dest)
        require(r.exporter.verify(dest) == receipts[name], "export verification")
        with ZipFile(dest) as z:
            reports = {n for n in z.namelist() if n.endswith("/result.json")}
            require(json.loads(z.read("status.json"))[name]["detail"]["native_plan"] == plan["native_plan"]
                    and reports == {k + "/result.json" for k in receipts}
                    and not json.loads(z.read("index.json"))["malformed_or_large"], "export coverage")
            data = z.read(name + "/result.json")
            report = json.loads(data)
            require(report["source"] == "synthetic" and len(report["pairs"]) == detail["pairs"]
                    and not any(k in data for k in (b"token_ids", b"input_ids", b"emitted_sha256", b'"evidence"')),
                    "redaction")
        print(name, detail["pairs"], "synthetic paired batches", flush=True)
    require(len(receipts) == 8 and len(profiles) == 2 and sum(v["pairs"] for v in details) == 576
            and len({s for v in details for s in v["starts"]}) == 32, "incomplete matrix")
    with (root / "result.json").open("ab") as stream:
        stream.write(b" ")
    refused(lambda: r.exporter.pack(base, output / "tampered.zip"))
    save(output / "simulation.json", dict(hardware_evidence=False, execution_authorized=False,
                                         native_plan=plan["native_plan"], inputs_sha256=sha(path),
                                         fixed_jobs=len(fixed), native_jobs=len(details), paired_batches=576,
                                         exports=receipts, profile_exports=profiles))


def main(path, output):
    require(not output.resolve().is_relative_to(r.g.S), "write outside the extraction")
    plan = native.selection(r, path)
    require(plan["native_plan"] == digest({k: v for k, v in plan.items() if k != "native_plan"}), "plan digest")
    output.mkdir()
    with TemporaryDirectory() as tmp:
        simulate(plan, path, Path(tmp).resolve(), output)
    print("Offline native rehearsal passed. No hardware evidence or execution authority.")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
