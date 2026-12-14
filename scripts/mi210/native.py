"""Bounded MI210 follow-up. Plan offline from the verified extraction.

The supervisor retains its original protection, watchdog, time and byte
limits. The plan identifies the private inputs by hash and grants no execution authority.
"""

from contextlib import redirect_stdout
import json
from pathlib import Path
import runpy
import sys

from cdna2.io import digest, read, rows, sha
from scripts import dspark_device as device, dspark_pair as pair
from scripts.dspark_pair import require

PROFILES = {"profile-ordinary": "none", "profile-dspark": "dspark"}


def inputs(path, manifest):
    require(path.is_file() and not path.is_symlink() and sha(path) == pair.INPUT_SHA,
            "Expected the locked private DSpark inputs")
    cases = read(path)
    require(digest(cases) == pair.CASES_SHA and len(cases) == 12
            and {v["manifest_sha256"] for v in cases.values()} == {sha(manifest)}
            and sum(v["held_out"] for v in cases.values()) == 2, "Changed native workload manifest")
    return cases


def profile(fixed):
    require(len(fixed) == len(device.PREREQUISITES) and set(fixed) == set(device.PREREQUISITES)
            and list(fixed)[-3:] == ["smoke", "eager", "graph"]
            and all(fixed[k]["argv"][-1] == "--proof-v2" for k in ("smoke", "eager", "graph")),
            "Expected the complete fixed proof-v2 plan")
    jobs = dict(fixed)
    for repeats in (3, 5):
        for n in (1, 2):
            folder = f"native-r{repeats}-c{n}"
            for mode in pair.MODES:
                eager = mode == "eager"
                name = folder + ("-eager" if eager else "-graph")
                args = ["bash", "scripts/rocm-python.sh", "--native-study",
                        "-m", "scripts.dspark_device", "--execute", "--inputs", "/native-inputs.json",
                        "--controls", "/results", "--repeats", str(repeats), "--concurrency", str(n),
                        "--mode", mode, "--output", "/native/" + mode]
                # The first native job requires every fixed gate. Each
                # subsequent job also requires every preceding native result.
                jobs[name] = dict(name=name, profile="mini-parity", argv=args, needs=list(jobs),
                                  seconds=({3: 5400, 5: 7200} if eager else {3: 3000, 5: 3600})[repeats],
                                  native=dict(folder=folder, mode=mode, concurrency=n, repeats=repeats,
                                              measured_batches=12 * repeats // n))
    # Keep instrumentation out of the timed matrix. A failed diagnostic
    # cannot veto the other arm. Both require the complete fixed comparison.
    for name, method in PROFILES.items():
        jobs[name] = dict(name=name, profile="mini-parity", needs=list(fixed), seconds=1800,
                          argv=["bash", "scripts/rocm-python.sh", "--decode-profile",
                                "-m", "scripts.mi210.decode_profile", "--execute", "--method", method],
                          decode_profile=dict(method=method, mode="decode-graph", concurrency=1,
                                              input_tokens=1024, output_tokens=128, block=4))
    return jobs


def selection(r, path):
    root = r.g.S
    with redirect_stdout(sys.stderr):
        runpy.run_path(str(root / "scripts/parity-handoff.py"))["verify"](root)
    manifest = root / "configs/dspark-workloads.json"
    inputs(path, manifest)
    fixed = r.profile(**r.PROOF)
    jobs = profile(fixed)
    plan = dict(execution_authorized=False, fixed=r.PROOF, native_proof=3,
                site=r.g.SITE, base_plan=r.g.PLAN_SHA, reasoning_plan=digest(list(fixed.values())),
                inventory=sha(root / "SHA256SUMS"),
                manifest=sha(manifest), inputs_sha256=pair.INPUT_SHA, cases_sha256=pair.CASES_SHA,
                workloads=12, held_out=2, jobs=list(jobs.values()))
    return dict(plan, native_plan=digest(plan))


def check_study(root, spec, previous):
    """Reconstruct raw pairs and compare each prompt across cohorts and repeat counts."""
    plan = read(root / "plan.json")
    require(all(plan[k] == spec[k] for k in ("mode", "concurrency", "repeats"))
            and root.name == spec["mode"] and root.parent.name == spec["folder"]
            and len(plan["cases"]) == 12, "Wrong native job")
    report = pair.verify(root)
    require(len(report["pairs"]) == 2 * spec["measured_batches"]
            and len(report["draft_proofs"]) == 2
            and all(p["version"] == 3 and p["requests"] == 11 + 12 * spec["repeats"]
                    for p in report["draft_proofs"]), "Incomplete native study")
    # pair.verify has checked every engine, warmup, repeat and stop.
    answers = {}
    for batch in rows(root / "none-0/batches.jsonl"):
        for case, stream in zip(batch["cases"], batch["streams"], strict=True):
            answers[case] = digest([stream["output_token_ids"], stream["finish"]])
    require(answers.keys() == plan["cases"].keys(), "Missing workload")
    fingerprint = digest(answers)
    starts = {digest(s["start"]) for s in rows(root / "order.jsonl")}
    for detail in previous:
        require(detail["answers_sha256"] == fingerprint, "Greedy output or finish changed across jobs")
        require(starts.isdisjoint(detail["starts"]), "Reused native engine")
    return dict(answers_sha256=fingerprint, starts=sorted(starts), report_sha256=sha(root / "result.json"),
                measured_batches=spec["measured_batches"], pairs=len(report["pairs"]),
                concurrency=spec["concurrency"], mode=spec["mode"], repeats=spec["repeats"])


def check_device(job, base, site, mtp):
    spec = job["native"]
    root = base / spec["folder"] / spec["mode"]
    plan = read(root / "plan.json")
    require(plan["source"] == "device" and plan["build"] == site
            and (plan["checkpoint"], plan["mtp"]) == ("/model", "/mtp")
            and plan["controls"] == device.admission(base, site, mtp, require_v2=True),
            "Wrong native build, source or fixed receipts")
    status = read(base / "status.json")
    previous = []
    for name in job["needs"]:
        if name.startswith("native-"):
            folder, kind = name.rsplit("-", 1)
            prior = base / folder / ("eager" if kind == "eager" else "decode-graph")
            record = status[name]
            require(record["state"] == "pass" and record["code"] == 0
                    and sha(prior / "result.json") == record["detail"]["report_sha256"],
                    "Changed earlier native result")
            previous.append(record["detail"])
    return check_study(root, spec, previous)


def install(r, plan):
    c, g = r.c, r.g
    fixed = r.install(**r.PROOF)
    jobs = profile(fixed)
    require(list(jobs.values()) == plan["jobs"], "Native jobs changed")
    names = tuple(k for k in jobs if k not in fixed)
    environment, check = c.environment, c.check

    def prepare(run, job):
        env = environment(run, job)
        if "decode_profile" in job:
            # Reserve room for one raw trace plus the usual evidence margin.
            require(c.evidence_bytes(run) + 768 * 2**20 < c.protect(run)["evidence_cap"],
                    "Insufficient profiling headroom")
        if "native" in job:
            path = run / "inputs.private.json"
            inputs(path, g.S / "configs/dspark-workloads.json")
            env["CDNA2_NATIVE_INPUTS"] = str(path)
        return env

    def checked(name, base, newdirs, log):
        if name not in names:
            return check(name, base, newdirs, log)
        require(not newdirs, "Unexpected native server directory")
        if name in PROFILES:
            from scripts.mi210.decode_profile import check_profile
            detail = check_profile(base, name, PROFILES[name], g.SITE, g.MTP)
        else:
            detail = check_device(jobs[name], base, g.SITE, g.MTP)
        return dict(detail, native_plan=plan["native_plan"])

    # The ordinary profiler must never receive an MTP mount.
    c.JOBS, c.DRAFT = jobs, (*c.DRAFT, *(n for n in names if n != "profile-ordinary"))
    c.environment, c.check = prepare, checked
    return jobs


def main():
    import reasoning as r

    action, arg = sys.argv[1:]
    if action == "plan":
        print(json.dumps(selection(r, Path(arg)), indent=2))
        return
    require(action in ("queue", "watch"), "Expected plan, watch or queue")
    run = Path(arg).resolve(strict=True)
    cfg = r.c.protect(run)
    plan = selection(r, run / "inputs.private.json")
    require(cfg["native_plan"] == plan["native_plan"] and cfg["reasoning"] == plan["fixed"]
            and cfg["reasoning_plan"] == plan["reasoning_plan"], "Native plan drift")
    jobs = install(r, plan)
    if action == "watch":
        r.c.watch(run, cfg["work"], False)
    else:
        state = r.c.queue(run, cfg["work"])
        require(set(state) == set(jobs) and all(s["state"] == "pass" for s in state.values()),
                "Failed, blocked or incomplete native queue")


if __name__ == "__main__":
    main()
