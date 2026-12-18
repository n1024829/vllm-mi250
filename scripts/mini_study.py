"""Staged Mini selection on a single supervised server. No VM or provider operations."""
from collections import Counter
import math
from statistics import median
import time

from cdna2.io import append, atomic, digest, read, rows, save, sha
from scripts.dspark_pair import require
from scripts.mini_dspark_bench import GROUPS

INPUTS = "6a107158c07bf82b542104746b6b6b012887860a3852e452acec77a55a7bcf9f"
SEEDS = dict(screen=[121701], reverse=[121702], finalist=[121703, 121704], long=[121705, 121706])
LIMITS = dict(safety=1200, screen=1800, reverse=1800, finalist=3600, long=9900)
RESERVE = 75 * 60
MARGIN = 0.05
BASE = "bf16/greedy"
MIXED = "int8/greedy"


def policy():
    return dict(schema=1, execution_authorized=False, input_sha256=INPUTS, groups=GROUPS, seeds=SEEDS,
                margin=MARGIN, deadlines_s=LIMITS, shutdown_reserve_s=RESERVE, short_repeats=1,
                history=262144, retention=16384, long_budget=4096, max_multi_rows=168)


def summarize(rows):
    """One C4 observation per concurrent group. Keep incomplete responses explicit."""
    result = {}
    for n in (1, 4):
        batches = [r for r in rows if r["clients"] == n]
        requests = [x for r in batches for x in r["requests"]]
        require(batches and len(requests) == n*len(batches), "Incomplete load")
        counts = Counter()
        for batch in batches:
            counts.update(batch["counters"])
        require(counts["steps"] > 0, "No verification")
        completed = [x for x in requests if x["finish"] == "stop"]
        result[str(n)] = dict(requests=len(requests), completed=len(completed),
            capped=len(requests)-len(completed), completed_s=median(x["elapsed"] for x in completed)
            if completed else None, elapsed_s=median(x["elapsed"] for x in requests),
            ttft_s=median(x["ttft"] for x in requests), decode_tps=median(x["decode_tps"] for x in requests),
            aggregate_tps=median(b["aggregate_tps"] for b in batches),
            emitted_per_step=sum(x["tokens"]-1 for x in requests)/counts["steps"],
            steps=counts["steps"], accepted_by_position=[counts[f"pos{i}"] for i in range(7)])
    return result


def validate_batches(stage, batches):
    """Do not pool incomplete seeds, groups, client loads, or long-cache hits."""
    expected = Counter()
    for seed in SEEDS[stage]:
        if stage == "long":
            groups = [SEEDS[stage].index(seed)]
        else:
            groups = range(3 if stage == "finalist" else 2)
        for group in groups:
            expected[seed, group, 1] = 1 if stage == "long" else 4
            expected[seed, group, 4] = 1
    require(Counter((b["seed"], b["group"], b["clients"]) for b in batches) == expected,
            "Missing or duplicated cohort")
    for b in batches:
        require(len(b["requests"]) == b["clients"] and
                b["expected_hits"] == (262144 if stage == "long" else None)
                and math.isfinite(b["aggregate_tps"]) and b["aggregate_tps"] > 0, "Invalid cohort")
        for r in b["requests"]:
            require(all(math.isfinite(r[k]) and r[k] > 0 for k in ("ttft", "elapsed", "decode_tps"))
                    and r["elapsed"] >= r["ttft"] and r["finish"] in ("stop", "length")
                    and (stage != "long" or (r["finish"] == "length" and r["tokens"] == 256)),
                    "Incomplete request")


def compare(left, right, *, long=False):
    """All ratios are challenger / incumbent. Lower latency and higher rate win."""
    def index(rows):
        result = {}
        for b in rows:
            key = (b["seed"], b["clients"], b["group"], tuple(x["prompt"] for x in b["requests"]))
            require(key not in result and b["clients"] in (1, 4) and len(key[-1]) == b["clients"],
                    "Duplicate or malformed measurement")
            result[key] = b
        return result

    a, b = index(left), index(right)
    require(a.keys() == b.keys(), "Mismatched samples")
    metrics, groups = {1: [], 4: []}, {}
    times = {1: [[], []], 4: [[], []]}
    complete = {1: [0, 0], 4: [0, 0]}
    for key, x in a.items():
        seed, n, group, _ = key
        y = b[key]
        for i, batch in enumerate((x, y)):
            for r in batch["requests"]:
                require(r["finish"] in ("stop", "length") and
                        all(math.isfinite(z) and z > 0 for z in
                            (r["elapsed"], r["decode_tps"], r["ttft"], batch["aggregate_tps"])),
                        "Invalid timing or finish")
                complete[n][i] += int(r["finish"] == "stop")
                times[n][i].append(r["ttft"])
        if n == 4:
            ratio = y["aggregate_tps"]/x["aggregate_tps"]
        else:
            l, r = x["requests"][0], y["requests"][0]
            if not long and (l["finish"] != "stop" or r["finish"] != "stop"):
                continue
            field = "decode_tps" if long else "elapsed"
            ratio = r[field]/l[field]
        metrics[n].append(ratio)
        groups.setdefault((n, seed if long else group), []).append(ratio)
    require(all(metrics.values()), "No matched primary sample")
    c1, c4 = (median(metrics[n]) for n in (1, 4))
    ttft = {str(n): median(y)/median(x) for n, (x, y) in times.items()}
    eligible = all(y >= x for x, y in complete.values()) and max(ttft.values()) <= 1+MARGIN
    def gain(n, ratio):
        return round((1-ratio if n == 1 and not long else ratio-1), 12)
    changes = [gain(1, c1), gain(4, c4)]
    split = min(changes) < -MARGIN and max(changes) > MARGIN
    by_group = {}
    for n in (1, 4):
        values = [gain(n, median(vals)) for (load, _), vals in groups.items() if load == n]
        by_group[str(n)] = values
        split |= min(values) < 0 < max(values) and max(map(abs, values)) >= MARGIN
    rates = (c1 if long else 1/c1, c4)
    worst = [max(1., *rates), max(1., *(1/v for v in rates))]
    return dict(eligible=eligible, split=split, c1_ratio=c1, c4_ratio=c4, ttft=ttft,
                completed={str(k): v for k, v in complete.items()}, matched_c1=len(metrics[1]),
                group_changes=by_group, worst=worst,
                advance=eligible and not split and max(changes) >= MARGIN and min(changes) >= -MARGIN)


def resolve(first, repeat, pooled):
    """A reversal stays provisional. Never override a failed completion or TTFT guard."""
    if not all(v["eligible"] for v in (first, repeat, pooled)):
        return False, "guard"
    if repeat["split"] and pooled["split"]:
        a, b = pooled["worst"]
        return b < a and not math.isclose(a, b), "minimax"
    if repeat["advance"] and pooled["advance"]:
        return True, "confirmed"
    return False, "inconclusive"


def audit(out):
    """Check the compact report and every successful job before offline collection."""
    summary = out/"summary.json"
    require((out/"summary.sha256").read_text().strip() == sha(summary)+"  summary.json",
            "Summary checksum mismatch")
    report = read(summary)
    require(digest(read(out/"policy.json")) == digest(policy()), "Different study policy")
    for index, attempt in enumerate(report["attempts"], 1):
        path = out/f"job-{index:02d}"
        if attempt["status"] == "passed":
            result = read(path/"result.json")
            require(digest(result) == attempt["result_sha256"], "Changed job result")
            if attempt["stage"] != "safety":
                validate_batches(attempt["stage"], result["batches"])
                require(result["metrics"] == summarize(result["batches"]), "Inconsistent metrics")
                require(rows(path/"batches.jsonl") == result["batches"], "Changed batch log")
        elif attempt["status"] in ("failed", "timeout"):
            require(sha(path/"failure.json") == attempt["failure_sha256"], "Changed failure")
            require(read(path/"failure.json").get("boundary") == attempt.get("boundary"),
                    "Changed boundary diagnostic")
        else:
            require(attempt["status"] == "refused", "Unfinished measurement")
    require(report["status"] in ("complete", "stopped"), "Incomplete study")
    return report


class Study:
    def __init__(self, driver, out, *, mixed, end, clock=time.time):
        require(math.isfinite(end) and type(mixed) is bool, "Invalid study bounds")
        self.driver, self.out, self.mixed = driver, out, mixed
        self.clock, self.cutoff = clock, end-RESERVE
        self.current = None
        self.retry = False
        self.data = dict(synthetic=driver.synthetic, execution_authorized=False, status="running",
                         starts=0, attempts=[], decisions=[], short_requests=0, skipped=[])
        out.mkdir(parents=True)
        save(out/"policy.json", policy())

    def record(self, event, **details):
        append(self.out/"journal.jsonl", dict(event=event, **details))
        save(self.out/"summary.json", self.data)
        atomic(self.out/"summary.sha256", sha(self.out/"summary.json")+"  summary.json\n")

    def close(self):
        self.current = None
        self.driver.close()

    def attempt(self, stage, config, *, optional=False):
        limit = LIMITS[stage]
        now = self.clock()
        record = dict(stage=stage, config=config, status="pending")
        self.data["attempts"].append(record)
        if now + limit > self.cutoff:
            record["status"] = "refused"
            self.record("deadline", **record)
            raise TimeoutError("Insufficient time before collection reserve")
        deadline = now + limit
        index = len(self.data["attempts"])
        path = self.out/f"job-{index:02d}"
        path.mkdir()
        self.record("begin", **record)
        try:
            with self.driver.limit(deadline):
                identity = (config, stage == "long")
                if self.current != identity:
                    self.close()
                    self.data["starts"] += 1
                    self.driver.start(config, stage == "long", self.out/f"start-{self.data['starts']:02d}")
                    self.current = identity
                record["start"] = self.data["starts"]
                result = self.driver.run(stage, SEEDS.get(stage, []), path)
                if self.clock() >= deadline:
                    raise TimeoutError("Stage deadline exceeded")
                if stage != "safety":
                    batches = result["batches"]
                    validate_batches(stage, batches)
                    result["metrics"] = summarize(batches)
                    require(result["peak_hbm_bytes"] > 0, "Missing HBM")
                    if stage != "long":
                        expected = 48 if stage == "finalist" else 16
                        require(sum(x["clients"] for x in batches) == expected, "Wrong request count")
                        self.data["short_requests"] += expected
                save(path/"result.json", result)
                record.update(status="passed", result_sha256=digest(result))
                self.record("finish", **record)
                return result
        except Exception as exc:
            record.update(status="timeout" if isinstance(exc, TimeoutError) else "failed",
                          error=type(exc).__name__)
            if stage == "long" and isinstance(exc, ValueError) and "start" in record:
                from scripts.mini_trace import inspect_phase
                directory = self.out/f"start-{record['start']:02d}"
                try:
                    phase = read(directory/"draft-phase.json")["phase"]
                    record["boundary"] = inspect_phase(directory, phase, 262912)
                except (OSError, ValueError, KeyError, TypeError, IndexError):
                    # A truncated or unrelated trace must never mask the original failure.
                    pass
            save(path/"failure.json", dict(record, reason=str(exc)))
            record["failure_sha256"] = sha(path/"failure.json")
            self.record("failure", **record)
            self.close()
            if optional and isinstance(exc, ValueError):
                return None
            raise

    def choose(self, stage, incumbent, candidate, screens):
        decision = dict(stage=stage, incumbent=incumbent, challenger=candidate, winner=incumbent)
        self.data["decisions"].append(decision)
        a, b = screens[incumbent], screens[candidate]
        reason = "invalid"
        if b is not None:
            try:
                scores = compare(a["batches"], b["batches"])
            except ValueError:
                decision["invalid"] = "unmatched samples"
                scores = None
            if scores is not None:
                decision["comparison"] = scores
                win = scores["advance"]
                reason = "margin" if scores["eligible"] else "guard"
                if scores["eligible"] and scores["split"]:
                    reason = "repeat-spent"
                    if not self.retry:
                        self.retry = True
                        # Reverse the original order and use a fresh seed on both.
                        rb = self.attempt("reverse", candidate, optional=True)
                        ra = self.attempt("reverse", incumbent, optional=True) if rb else None
                        reason = "invalid-repeat"
                        if ra and rb:
                            try:
                                repeat = compare(ra["batches"], rb["batches"])
                                pooled = compare(a["batches"]+ra["batches"], b["batches"]+rb["batches"])
                                decision.update(repeat=repeat, pooled=pooled)
                                win, reason = resolve(scores, repeat, pooled)
                            except ValueError:
                                decision["invalid"] = "unmatched repeat"
                if win:
                    decision["winner"] = candidate
        decision["reason"] = reason
        self.record("decision", **decision)
        return decision["winner"]

    def execute(self):
        mixed = self.mixed
        skipped = self.data["skipped"]
        if mixed:
            self.attempt("safety", "bf16/ordinary")
            mixed = self.attempt("safety", "int8/ordinary", optional=True) is not None
            if not mixed:
                skipped.append("mixed failed ordinary safety")
        else:
            skipped.append("ordinary pair and mixed cache excluded before booking")
        screens = {BASE: self.attempt("screen", BASE)}
        winner = BASE
        if mixed:
            screens[MIXED] = self.attempt("screen", MIXED, optional=True)
            winner = self.choose("cache", BASE, MIXED, screens)
            mixed = screens[MIXED] is not None
            if not mixed:
                skipped.append("mixed failed packed screen")
        greedy = winner
        candidate = greedy.split("/")[0]+"/probabilistic"
        screens[candidate] = self.attempt("screen", candidate, optional=True)
        winner = self.choose("sampler", greedy, candidate, screens)
        if mixed:
            skipped.append("probabilistic draft on discarded short cache")
        for finalist in dict.fromkeys((winner, greedy, BASE)):
            result = self.attempt("finalist", finalist, optional=finalist != BASE)
            if result:
                break
            if finalist == MIXED:
                mixed = False
            skipped.append("withdrawn finalist "+finalist)
        self.data["short"] = dict(config=finalist, metrics=result["metrics"],
                                  peak_hbm_bytes=result["peak_hbm_bytes"], absolute_only=True)
        self.record("finalist", config=finalist)
        sampler = finalist.split("/")[1]
        control = self.attempt("long", "bf16/"+sampler)
        long = dict(winner="bf16", sampler=sampler, reason="only eligible cache")
        self.data["long"] = long
        if mixed:
            challenge = self.attempt("long", "int8/"+sampler, optional=True)
            if challenge:
                scores = compare(control["batches"], challenge["batches"], long=True)
                long.update(winner="int8" if scores["advance"] else "bf16", comparison=scores,
                            reason="inconclusive" if scores["split"] else "margin or guard")
                if scores["advance"]:
                    control = challenge
            else:
                long.update(reason="invalid mixed long run")
        long.update(metrics=control["metrics"], peak_hbm_bytes=control["peak_hbm_bytes"],
                    capacity=control["capacity"], cold_ttft_s=control["cold_ttft_s"])
        self.record("long", winner=long["winner"])

    def run(self):
        try:
            try:
                self.execute()
            finally:
                self.close()
        except Exception as exc:
            self.data.update(status="stopped", error=type(exc).__name__)
            self.record("stopped")
            raise
        self.data["status"] = "complete"
        self.record("complete")
        return audit(self.out)
