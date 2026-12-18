"""Paired 4K diagnostic. Reuse the original natural-answer decision function."""
from statistics import median

from cdna2.io import digest, save
from scripts import mini_dspark_bench as bench, mini_study as study
from scripts.dspark_pair import require
from scripts.mi210.chunk_device import cohort
from scripts.mini_study_driver import replay_counts

SEEDS = (181211, 181212)
ARMS = ("greedy", "probabilistic")
JOBS = [(seed, arm) for i, seed in enumerate(SEEDS) for arm in ARMS[::1-2*i]]


def matrix(cases):
    groups = {digest(cases[name]["input_ids"]): i for i, names in enumerate(bench.GROUPS[:2]) for name in names}
    for mode in ("fixed", "natural"):
        for items in bench.cohorts(cases):
            group = groups[digest(items[0]["input_ids"])]
            if mode == "fixed":
                items = [dict(x, max_tokens=32) for x in items]
            yield mode, group, items


def measure(driver, seed, arm):
    """Run after Device.start's admission and shrink on this start. No service entry point."""
    cfg = driver.settings
    require((seed, arm) in JOBS and cfg["sampler"] == arm and cfg["target"] == "bf16"
            and cfg["length"] == 4096 and cfg["sampling"] == bench.SAMPLING and driver.index == 1
            and cfg["argv"] == bench.serve.mini_dspark_command(arm, 4096), "Wrong configuration")
    start = driver.offset()
    warm = []
    for _ in range(3):
        for n in (1, 4):
            items = [dict(input_ids=[130+i]*32, max_tokens=32) for i in range(n)]
            warm.append(cohort(driver, items, seed, "fixed", True)["proof"])
    replay_counts(driver.graph_log(start), warm)
    start = driver.offset()
    result = []
    for mode, group, items in matrix(driver.inputs["cases"]):
        data = cohort(driver, items, seed, "fixed" if mode == "fixed" else "application", True)
        proof, m = data["proof"], data["metrics"]
        proof.update(group=group, mode=mode, accepted=m["accepted_by_position"],
                     emitted=m["emitted_per_step"], steps=m["steps"], overlap=m["decode_fraction"][-1])
        result.append(proof)
    graphs = replay_counts(driver.graph_log(start), result)
    driver.check_dispatch(driver.directory, cfg)
    record = dict(seed=seed, arm=arm, batches=result, site=cfg["site_sha256"],
                  peak=driver.peak(), graphs=graphs)
    save(driver.directory/"repeat.private.json", record)
    return record


def evaluate(records, cases, reviews):
    """Review keys are (seed, draft, clients, prompt digest). Caps get no correctness credit."""
    require([(r["seed"], r["arm"]) for r in records] == JOBS and len({r["site"] for r in records}) == 1,
            "Unbalanced or unmatched starts")
    by_arm = {}
    reviewed = set()
    for r in records:
        seed, arm = r["seed"], r["arm"]
        require(0 < r["peak"] <= 64*2**30 and r["graphs"], "Missing memory or graphs")
        by_arm[seed, arm] = by_mode = {"natural": [], "fixed": []}
        for (mode, group, items), b in zip(matrix(cases), r["batches"], strict=True):
            n = len(items)
            require((b["mode"], b["group"], b["clients"], b["seed"]) == (mode, group, n, seed)
                    and b["target_widths"] and b["draft_widths"] and b["overlap"] > 0
                    and b["expected_hits"] is None and len(b["accepted"]) == 7 and b["steps"] > 0
                    and b["emitted"] > 0 and b["aggregate_tps"] > 0, "Missing sampler evidence")
            for item, req in zip(items, b["requests"], strict=True):
                require(req["prompt"] == digest(item["input_ids"]) and 1 < req["tokens"] <= item["max_tokens"]
                        and 0 < req["ttft"] < req["elapsed"] and req["decode_tps"] > 0, "Wrong stream")
                if mode == "fixed":
                    require(req["tokens"] == 32 and req["finish"] == "length", "Early fixed exit")
                else:
                    key = seed, arm, n, req["prompt"]
                    grade = reviews[key]
                    require(key not in reviewed and ((req["finish"] == "length" and grade == "cap"
                            and req["tokens"] == item["max_tokens"]) or (req["finish"] == "stop"
                            and grade in ("correct", "incorrect", "ambiguous"))), "Invalid blind review")
                    reviewed.add(key)
            by_mode[mode].append(b)
    require(reviewed == reviews.keys(), "Unexpected answer grade")
    comparisons = {}
    fixed = {}
    for seeds in [(s,) for s in SEEDS]+[SEEDS]:
        name = "pooled" if len(seeds) > 1 else str(seeds[0])
        a, b = [[x for s in seeds for x in by_arm[s, arm]["natural"]] for arm in ARMS]
        outcome = study.compare(a, b)
        counts = {str(n): [sum(g == "correct" for (s, d, load, _), g in reviews.items()
                                if s in seeds and d == arm and load == n) for arm in ARMS] for n in (1, 4)}
        outcome["correct"] = counts
        outcome["passes"] = outcome["advance"] and all(y >= x for x, y in counts.values())
        comparisons[name] = outcome
        fixed[name] = {}
        for n in (1, 4):
            def rates(arm):
                return [batch["aggregate_tps"] if n == 4 else batch["requests"][0]["decode_tps"]
                        for seed in seeds for batch in by_arm[seed, arm]["fixed"] if batch["clients"] == n]
            ratios = [y/x for x, y in zip(rates(ARMS[0]), rates(ARMS[1]), strict=True)]
            fixed[name][str(n)] = dict(median=median(ratios), ratios=ratios)
    return dict(natural=comparisons, fixed=fixed, eligible_for_review=all(c["passes"] for c in comparisons.values()))
