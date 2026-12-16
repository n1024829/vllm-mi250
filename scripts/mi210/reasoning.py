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
ZERO = "reasoning-zero"
BASE = dict(c.JOBS)
SHORT = dict(arms=[], scores=False, full=True, budgets=True)
CANDIDATE = dict(SHORT, response_policy="reserve64")
PROOF = dict(CANDIDATE, draft_proof=2)


def profile(arms, scores, full, budgets=False, response_policy=None, draft_proof=1, short_eager=False):
    g.need(type(scores) is type(full) is type(budgets) is bool and isinstance(arms, list)
           and len(set(arms)) == len(arms) and set(arms) <= set(probe.ARMS), "invalid profile")
    command = ["bash", "scripts/rocm-python.sh", "tests/inkling_helpers/mini_probe.py"]
    for arm in arms:
        command.extend(["--arm", arm])
    if scores:
        command.append("--scores")
    if budgets:
        command.append("--thinking-budgets")
    jobs = {k: BASE[k] for k in ("runtime_cpu", "register")}
    jobs[NAME] = dict(name=NAME, needs=["register"], profile="mini-parity",
                      argv=command, seconds=1200)
    if full:
        for name, job in BASE.items():
            if name not in jobs:
                jobs[name] = dict(job, needs=job["needs"] + [NAME])
    if response_policy is not None:
        g.need(dict(arms=arms, scores=scores, full=full, budgets=budgets,
                    response_policy=response_policy) == CANDIDATE, "invalid response policy plan")
        for name in (NAME, "model-eager", "model-decode-graph"):
            argv = jobs[name]["argv"]
            g.need(argv[:2] == ["bash", "scripts/rocm-python.sh"], "unexpected API launcher")
            jobs[name]["argv"] = [*argv[:2], "--mini-response-policy", response_policy, *argv[2:]]
    g.need(type(draft_proof) is int and draft_proof in (1, 2), "invalid draft proof")
    if draft_proof == 2:
        g.need(response_policy == "reserve64", "v2 requires the complete candidate plan")
        for name in ("smoke", "eager", "graph"):
            argv = jobs[name]["argv"]
            g.need(argv[2:6] == ["-m", "cdna2.spec_bench", "--method", "dspark"], "wrong draft job")
            jobs[name]["argv"] = [*argv, "--proof-v2"]
    g.need(type(short_eager) is bool and (not short_eager or draft_proof == 2), "invalid short profile")
    if short_eager:
        jobs[NAME]["argv"].append("--decode-graph")
        eager = jobs.pop("model-eager")
        eager["needs"] = [*eager["needs"], "model-decode-graph"]
        eager["argv"] = [*eager["argv"], *(f"--deselect={g.MODEL_FILE}::{n}" for n in g.APPLICATION_NODES)]
        ordered = {}
        for key, job in jobs.items():
            ordered[key] = job
            if key == "model-decode-graph":
                ordered["model-eager"] = eager
        return ordered
    return jobs


def install(arms, scores, full, budgets=False, response_policy=None, draft_proof=1, short_eager=False):
    jobs = profile(arms, scores, full, budgets, response_policy, draft_proof, short_eager)
    mode = "decode-graph" if short_eager else "eager"
    c.JOBS = jobs
    # The base packer exports receipt.json but drops unknown fields. Extend
    # its allowlist only in this process. Unknown values remain hashed.
    exporter.FIELDS.update("""
        reasoning reasoning-zero matched_controls matched_positive zero_completed baseline_sha256
        arm original_match complete markers sampling temperature seed eos_id ignore_eos
        stop_token_ids stop min_tokens skip_special_tokens thinking_token_budget enable_thinking
        declaration continued difference prompt_difference low_difference structural index left right
        marker gap subset_rank budgets boundary ended_at_budget longest_block reopened symbol original_sha256
    """.split())
    allowed = {*probe.CONTROLS, *probe.ARMS, *probe.MARKERS.values(), "original",
               "minimal", "payload", "exhausted", NAME, ZERO}
    scrub = exporter.scrub

    def redact(value):
        return value if isinstance(value, str) and value in allowed else scrub(value)

    exporter.scrub = redact

    def validate(directory, policy):
        g.worker(directory, mode, response_policy=policy)
        data = read(directory / "receipt.json")
        probe.check_mode(data, mode, directory)
        if budgets:
            probe.verify_budgets(directory, data)
        # Only the original five complete controls can admit the remaining jobs.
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

    def check(name, base, newdirs, log):
        original = base / probe.DIRECTORY
        if name == NAME:
            g.need(newdirs == {original}, "wrong diagnostic server")
            return validate(original, response_policy)
        if name == ZERO:
            from scripts.cpu_responses import compare_zero

            g.need(not newdirs and response_policy == "reserve64" and budgets, "wrong zero comparison")
            baseline = read(base / "status.json")[NAME]
            g.need(baseline["state"] == "pass" and baseline["code"] == 0
                   and baseline["detail"] == validate(original, response_policy), "changed baseline")
            candidate = base / ZERO / probe.DIRECTORY
            detail = validate(candidate, "reserve64-zero")
            data = read(candidate / "receipt.json")
            comparison = compare_zero(read(original / "receipt.json"), data, mode=mode)
            # Independently check the raw zero rows, including the JSON content.
            expected = read(probe.serve.DATA / "prompts.json")["screening"][5]["json"]
            for key in probe.ANSWERS:
                raw = read(candidate / "private" / (key.replace("/", "-") + "-budget-0.json"))
                choice, = raw["choices"]
                ids = choice["token_ids"]
                g.need(ids[:2] == [probe.MODEL, probe.TEXT] and ids[-2:] == [probe.END, probe.EOS],
                       "missing zero answer frame")
                if key == "screening-5/none":
                    g.need(json.loads(choice["message"]["content"]) == expected, "wrong zero JSON")
            return dict(comparison, calls_sha256=detail["calls_sha256"],
                        baseline_sha256=baseline["detail"]["calls_sha256"])
        if draft_proof == 2 and name in ("smoke", "eager", "graph"):
            return g.check(name, base, newdirs, log, draft_proof=draft_proof)
        if response_policy is not None and name in ("model-eager", "model-decode-graph"):
            return g.check(name, base, newdirs, log, response_policy=response_policy, short_eager=short_eager)
        return g.check(name, base, newdirs, log)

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
        profiles = {"short": SHORT, "reserve64": CANDIDATE, "proof-v2": PROOF}
        settings = profiles[sys.argv[2]] if sys.argv[2] in profiles else json.loads(sys.argv[2])
        plan = list(profile(**settings).values())
        print(json.dumps(dict(execution_authorized=False, reasoning=settings,
                              reasoning_plan=g.digest(plan), jobs=plan), indent=2))
    else:
        main()
