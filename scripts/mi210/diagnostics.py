"""Optional Mini diagnostics on a protected MI210. Never starts a VM.

The expert probes exercise individual operations with real weights. They have
no serving path and cannot substitute for an end-to-end fusion comparison.
"""
import json
import math
from pathlib import Path
from statistics import median
import sys


ARMS = ("control", "A", "activation", "B")
PROBES = {"probe-" + arm: arm for arm in ARMS}


def profile(base, reasoning, full):
    """Build the dependency graph without mutating either input plan."""
    if type(full) is not bool:
        raise ValueError("Expected a boolean full setting")
    jobs = {k: base[k] for k in ("runtime_cpu", "register", "gpu")}
    argv = list(reasoning["argv"])
    if "--thinking-budgets" in argv:
        if not full or any(flag in argv for flag in ("--cutoffs", "--scores", "--arm")):
            raise ValueError("Use the short reasoning probe alone in the full budget plan")
    else:
        argv.append("--cutoffs")
    jobs["reasoning"] = dict(reasoning, needs=["gpu"], argv=argv)
    jobs["witness"] = base["witness"]
    for name, arm in PROBES.items():
        jobs[name] = dict(name=name, profile=arm, seconds=600,
                          needs=["gpu"] if arm == "control" else ["probe-control"],
                          argv=["bash", "scripts/rocm-python.sh", "-m", "cdna2.fusion_probe",
                                arm, "--checkpoint", "/model", "--output", "/results/" + name])
    jobs["tiles"] = dict(name="tiles", profile="mini-parity", seconds=1200, needs=["probe-control"],
                         argv=["bash", "scripts/rocm-python.sh", "-u", "-m", "cdna2.packed_timing",
                               "--checkpoint", "/model", "--output", "/results/tiles", "--schedule"])
    jobs["architecture"] = base["architecture"]
    if full:
        for name, job in base.items():
            if name not in jobs:
                jobs[name] = job
        # Independent diagnostics can finish after a chat failure. The draft
        # comparison still needs every original prerequisite and all controls.
        jobs["smoke"] = dict(base["smoke"], needs=[*base["smoke"]["needs"], "reasoning"])
    return jobs


def check_tiles(config, records, site):
    if config["build_sha256"] != site or config["schedule"] is not True:
        raise ValueError("Wrong tile build")
    expected = [(layer, projection, tokens) for layer in (0, 20)
                for projection in ("w13", "w2") for tokens in (1, 2, 16, 512)]
    for row, (layer, projection, tokens) in zip(records, expected, strict=True):
        if ((row["layer"], row["projection"], row["tokens"]) != (layer, projection, tokens)
                or row["format"] != ("nvfp4" if layer == 0 else "mxfp8")
                or row["seed"] != 20261212 or row["solo_vs_batch"] is not (tokens > 1)):
            raise ValueError("Wrong projection fixture")
        variants = {"grouped", "selected", "stages-2", "stages-3", "kpack-2",
                    "waves-2", "waves-3", "waves-4"}
        required = {"grouped", "selected", "waves-3"}
        if layer == 0 and tokens == 1:
            variants.add("waves-3-nv16")
            required.add("waves-3-nv16")
        times = row["samples_ms"]
        if (set(times) != set(row["median_ms"]) or not required <= set(times)
                or set(times) & set(row["rejected"]) or set(times) | set(row["rejected"]) != variants):
            raise ValueError("Incomplete projection sweep")
        for key, samples in times.items():
            if (len(samples) != 12 or not all(math.isfinite(t) and t > 0 for t in samples)
                    or median(samples) != row["median_ms"][key]):
                raise ValueError("Incomplete or invalid tile timing")
    return dict(count=len(expected), diagnostic=True)


def sites(root, control):
    from cdna2 import fusion
    paths = {arm: control if arm == "control" else root / arm / "site" for arm in ARMS}
    return paths, {arm: fusion.verify(p, arm, control) for arm, p in paths.items()}


def allow_followups(exporter):
    """Keep numerical Mini follow-up receipts usable after redaction."""
    exporter.FIELDS.update("""
        admitted required_gib available_gib estimated_limit capacity cached_tokens expected_hits
        retention parity required_bytes peak_partial_bytes launches tokens direct chunk_budget
        warmup timings complete branches graph_repeats exact replay rejected waves splits median_ms samples_ms
    """.split())
    labels = {"local", "full", "warmup", "measured", "amber", "cobalt", "jade"}
    labels.update(f"{kind}-{i}" for kind in ("symbol", "json") for i in range(6))
    original = exporter.scrub
    exporter.scrub = lambda value: value if isinstance(value, str) and value in labels else original(value)


def install(r, jobs, paths, identities):
    from cdna2 import fusion
    from cdna2.io import read, rows, save, sha
    from scripts.fusion_bench import match_probes, validate_probe

    c, g, probe = r.c, r.g, r.probe
    budgets = "--thinking-budgets" in jobs["reasoning"]["argv"]
    if budgets:
        r.install(**r.SHORT)
    else:
        r.install(list(probe.ARMS), True, False)
    check_original, environment = c.check, c.environment
    c.JOBS = jobs
    # Only digest and numerical fields. Never export raw responses or model inputs.
    allow_followups(r.exporter)
    r.exporter.FIELDS.update(PROBES)
    r.exporter.FIELDS.update("""
        tiles cutoffs original_sha256 samples_ms median_ms grouped selected stages-2 stages-3 kpack-2
        waves-2 waves-3 waves-4 waves-3-nv16 graph_repeats solo_vs_batch tokens projection format
        arm seed eager_sha256 replay_sha256 replay isolation
    """.split())
    scrub = r.exporter.scrub
    allowed = {*ARMS, *PROBES, "tiles", "w13", "w2", "nvfp4", "mxfp8"}
    r.exporter.scrub = lambda v: v if isinstance(v, str) and v in allowed else scrub(v)

    def env(run, job):
        values = environment(run, job)
        if job["name"] in PROBES:
            arm = PROBES[job["name"]]
            g.need(fusion.verify(paths[arm], arm, paths["control"]) == identities[arm], "site drift")
            cache = run / "cache" / job["name"]
            cache.mkdir()
            values.update(CDNA2_PLUGIN_SITE=str(paths[arm]), CDNA2_KERNEL_CACHE=str(cache))
        return values

    def checked(name, base, newdirs, log):
        if name == "reasoning" and not budgets:
            directory = base / probe.DIRECTORY
            receipt = read(directory / "receipt.json")
            expected = []
            for key in probe.ANSWERS:
                root = directory / "private"
                prefix = key.replace("/", "-")
                raw = read(root / (prefix + "-original.json"))
                choice, = raw["choices"]
                if choice["finish_reason"] == "length" and choice["token_ids"][-1] != probe.EOS:
                    expected.append(probe.cutoff_summary(
                        key, raw["prompt_token_ids"], choice["token_ids"], read(root / (prefix + "-cutoff.json"))))
            g.need(receipt["cutoffs"] == expected, "cutoff evidence changed")
        if name == "tiles":
            return check_tiles(read(base / name / "config.json"), rows(base / name / "components.jsonl"), g.SITE)
        if name not in PROBES:
            return check_original(name, base, newdirs, log)

        def load(arm):
            value = read(base / ("probe-" + arm) / "probe.json")
            g.need(not value.get("synthetic"), "synthetic receipt")
            return validate_probe(value, arm, identities[arm])

        arm = PROBES[name]
        data = load(arm)
        # Reduce each tensor map to a single digest. In particular, do not
        # allowlist an "ids" field in the general purpose receipt exporter.
        save(base / name / "receipt.json", dict(
            diagnostic=True, arm=arm, build_sha256=identities[arm],
            checks=[dict(format=row["format"], tokens=row["tokens"], seed=row["seed"],
                         eager=row["eager"], replay=row["replay"], isolation=row["isolation"],
                         eager_sha256=g.digest(row["eager_sha256"]),
                         replay_sha256=g.digest(row["replay_sha256"])) for row in data["cases"]]))
        if arm != "control":
            control = base / "probe-control" / "probe.json"
            previous = read(base.parent / "status.json")["probe-control"]["detail"]
            g.need(previous["calls_sha256"] == sha(control), "changed control")
            match_probes(load("control"), data)
        return dict(diagnostic=True, count=len(data["cases"]), build_sha256=identities[arm],
                    calls_sha256=sha(base / name / "probe.json"))

    c.check, c.environment = checked, env


def main():
    import reasoning as r
    from cdna2.io import digest, read

    action, folder = sys.argv[1:3]
    root = Path(folder).resolve(strict=True)
    paths, identities = sites(root, r.g.S / "staging/mini-parity/site")
    if action == "plan":
        full = {"component": False, "full": True, "budgets": True}[sys.argv[3]]
        budgets = sys.argv[3] == "budgets"
    else:
        run = Path(sys.argv[3]).resolve(strict=True)
        cfg = r.c.protect(run)
        full = cfg["diagnostic_full"]
        budgets = cfg.get("diagnostic_budgets", False)
        r.g.need(type(budgets) is bool, "invalid diagnostic_budgets")
    reason = (r.profile(**r.SHORT) if budgets else r.profile(list(r.probe.ARMS), True, False))["reasoning"]
    jobs = profile(r.BASE, reason, full)
    selection = dict(sites=identities, jobs=list(jobs.values()), plan_sha256=r.g.PLAN_SHA)
    if action == "plan":
        print(json.dumps(dict(execution_authorized=False, diagnostic_full=full,
                              **({"diagnostic_budgets": True} if budgets else {}),
                              diagnostic_plan=digest(selection), **selection), indent=2))
        return
    r.g.need(cfg["diagnostic_plan"] == digest(selection), "diagnostic plan drift")
    install(r, jobs, paths, identities)
    if action == "watch":
        r.c.watch(run, cfg["work"], False)
    elif action == "queue":
        state = r.c.queue(run, cfg["work"])
        r.g.need(set(state) == set(jobs) and all(v["state"] == "pass" for v in state.values()),
                 "review failed, blocked or incomplete diagnostics")
    else:
        raise ValueError("Expected plan, watch or queue")


if __name__ == "__main__":
    main()
