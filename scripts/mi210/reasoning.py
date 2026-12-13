"""Optional MI210 gate ahead of the unchanged 17-job qualification plan.

Run from a verified extraction only. No VM or provider operations. The original
supervisor owns the lock, startup checks, watchdog, timeout, caps and exports.
"""
import json
from pathlib import Path
import sys

import control as c
import exporter
import gates as g

sys.path.insert(0, str(g.S / "tests"))
from inkling_helpers import mini_probe as probe
from cdna2.io import read, sha

NAME = "reasoning"
BASE = dict(c.JOBS)


def profile(arms, scores, full):
    g.need(type(scores) is type(full) is bool and isinstance(arms, list)
           and len(set(arms)) == len(arms) and set(arms) <= set(probe.ARMS), "invalid profile")
    command = ["bash", "scripts/rocm-python.sh", "tests/inkling_helpers/mini_probe.py"]
    for arm in arms:
        command.extend(["--arm", arm])
    if scores:
        command.append("--scores")
    jobs = {k: BASE[k] for k in ("runtime_cpu", "register")}
    jobs[NAME] = dict(name=NAME, needs=["register"], profile="mini-parity",
                      argv=command, seconds=1200)
    if full:
        for name, job in BASE.items():
            if name not in jobs:
                jobs[name] = dict(job, needs=job["needs"] + [NAME])
    return jobs


def install(arms, scores, full):
    jobs = profile(arms, scores, full)
    c.JOBS = jobs
    # The base packer exports receipt.json but drops unknown fields. Extend
    # its allowlist only in this process. Unknown values remain hashed.
    exporter.FIELDS.update("""
        reasoning arm original_match complete markers sampling temperature seed eos_id ignore_eos
        stop_token_ids stop min_tokens skip_special_tokens thinking_token_budget enable_thinking
        declaration continued difference prompt_difference low_difference structural index left right
        marker gap subset_rank
    """.split())
    allowed = {*probe.CONTROLS, *probe.ARMS, *probe.MARKERS.values(), "original",
               "minimal", "payload", "exhausted", NAME}
    scrub = exporter.scrub

    def redact(value):
        return value if isinstance(value, str) and value in allowed else scrub(value)

    exporter.scrub = redact

    def check(name, base, newdirs, log):
        if name != NAME:
            return g.check(name, base, newdirs, log)
        directory = base / probe.DIRECTORY
        g.need(newdirs == {directory}, "wrong diagnostic server")
        g.worker(directory, "eager")
        data = read(directory / "receipt.json")
        result = probe.verify(data, arms, scores)
        for row in data["checks"]:
            file = row["case"].replace("/", "-") + "-" + row["arm"] + ".json"
            raw = read(directory / "private" / file)
            choice, = raw["choices"]
            ids = choice["token_ids"]
            g.need(g.digest(ids) == row["generated_sha256"]
                   and g.digest(raw["prompt_token_ids"]) == row["prompt_sha256"]
                   and len(ids) == row["generated"] == raw["usage"]["completion_tokens"]
                   and choice["finish_reason"] == row["raw_finish"]
                   and (ids[-1] == probe.EOS) == row["eos"]
                   and [[i, probe.MARKERS[x]] for i,x in enumerate(ids) if x in probe.MARKERS] == row["markers"],
                   "raw receipt drift")
        return dict(result, calls_sha256=sha(directory / "receipt.json"))

    c.check = check
    return jobs


def main():
    action, path = sys.argv[1:]
    run = Path(path).resolve(strict=True)
    cfg = c.protect(run)
    options = cfg["reasoning"]
    jobs = install(**options)
    g.need(cfg["reasoning_plan"] == g.digest(list(jobs.values())), "diagnostic plan drift")
    if action == "queue":
        c.queue(run, cfg["work"])
        state = read(run / "status.json")
        g.need(set(state) == set(jobs) and all(v["state"] == "pass" for v in state.values()),
               "inspect failed, blocked or incomplete receipts")
    elif action == "watch":
        c.watch(run, cfg["work"], False)
    else:
        raise ValueError("expected watch or queue")


if __name__ == "__main__":
    if sys.argv[1:2] == ["plan"]:
        settings = json.loads(sys.argv[2])
        plan = list(profile(**settings).values())
        print(json.dumps(dict(execution_authorized=False, reasoning=settings,
                              reasoning_plan=g.digest(plan), jobs=plan), indent=2))
    else:
        main()
