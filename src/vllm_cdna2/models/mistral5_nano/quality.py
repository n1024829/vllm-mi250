"""Offline Nano arithmetic comparisons. Never used by inference or the reference gate."""

import math
import re
from statistics import mean, stdev

from vllm_cdna2.io import digest
from vllm_cdna2.models.mistral5_nano.nano_full import require

SLICES = ("prose", "code", "reasoning", "retrieval")
SIZES = {"calibration": 4, "heldout": 88}
STEPS = 32
CAP = 64
ANSWER_CAP = 1024
RETRIEVAL_CAP = 512
ANSWER_PROTOCOL = "nano-quality-v2"
# For n=88 the upper tail at 55 under Binomial(88, 1/2) is 0.0123114.
ANSWER_MINIMUM = {"calibration": 3, "heldout": 55}
VOCAB = 262144
MARGIN = 0.05


def distributions(reference, candidate, labels):
    """Compare one paired teacher history. Input rows are full, unmasked logits."""
    import torch

    require(
        reference.ndim == 2
        and reference.shape == candidate.shape
        and reference.shape[0] == len(labels) > 0
        and reference.shape[1] >= 10
        and reference.dtype == candidate.dtype == torch.float32
        and reference.device == candidate.device
        and all(type(t) is int and 0 <= t < reference.shape[1] for t in labels),
        "Incomplete teacher rows",
    )
    ref, alt = [v.detach().double().log_softmax(-1) for v in (reference, candidate)]
    require(torch.isfinite(ref).all() and torch.isfinite(alt).all(), "Nonfinite log distribution")
    kl = (ref.exp() * (ref - alt)).sum(-1)
    require(kl.min() >= -1e-12, "Invalid KL")
    # Resolve ties by vocabulary ID, including ties at the top-ten boundary.
    a, b = [torch.argsort(v, descending=True, stable=True)[:, :10] for v in (ref, alt)]
    overlap = (a[:, :, None] == b[:, None, :]).any(-1).sum(-1)
    margin = ref.gather(1, a[:, :1])[:, 0] - ref.gather(1, a[:, 1:2])[:, 0]
    flipped = a[:, 0] != b[:, 0]
    index = torch.tensor(labels, device=ref.device)[:, None]
    nll = (ref - alt).gather(1, index).flatten()
    winners = (ref - alt).gather(1, a[:, :1]).abs().flatten()
    return dict(
        kl=kl.clamp_min(0).tolist(),
        overlap=overlap.tolist(),
        reference_nll=(-ref.gather(1, index).flatten()).tolist(),
        trial_nll=(-alt.gather(1, index).flatten()).tolist(),
        delta_nll=nll.tolist(),
        winner_error=winners.tolist(),
        near=int((flipped & (margin < MARGIN)).sum()),
        high=int((flipped & (margin >= MARGIN)).sum()),
        flips={int(i) + 1: float(margin[i]) for i in flipped.nonzero().flatten().tolist()},
    )


def summary(rows):
    """Token statistics for equally sized histories. Keep every worst case visible."""

    def collect(key):
        return [v for row in rows for v in row[key]]

    errors = sorted(map(abs, collect("delta_nll")))
    return dict(
        mean_kl=mean(collect("kl")),
        max_kl=max(collect("kl")),
        top10=mean(collect("overlap")) / 10,
        min_hits=min(collect("overlap")),
        p99=errors[math.ceil(0.99 * len(errors)) - 1],
        maximum=errors[-1],
        winner_max=max(collect("winner_error")),
        reference_perplexity=math.exp(mean(collect("reference_nll"))),
        trial_perplexity=math.exp(mean(collect("trial_nll"))),
        perplexity_change=math.expm1(mean(collect("delta_nll"))),
        near=sum(r["near"] for r in rows),
        high=sum(r["high"] for r in rows),
    )


def free_cap(case):
    """The frozen v1 case has no protocol field. Never reinterpret its receipts."""
    if "protocol" not in case:
        return CAP
    require(case["protocol"] == ANSWER_PROTOCOL, "Unknown quality protocol")
    return RETRIEVAL_CAP if case["id"][1] == "retrieval" else ANSWER_CAP


def differences(a, b, *, cap=CAP):
    """Return one-based first disagreement, including a different stop or length."""
    require(cap in (CAP, RETRIEVAL_CAP, ANSWER_CAP), "Invalid free cap")
    for row in (a, b):
        ids = row["tokens"]
        require(
            0 < len(ids) <= cap
            and all(type(t) is int and 0 <= t < VOCAB for t in ids)
            and 2 not in ids[:-1]
            and row["finish"] == ("stop" if ids[-1] == 2 else "length")
            and (ids[-1] == 2 or len(ids) == cap),
            "Invalid natural completion",
        )
    for pos, (x, y) in enumerate(zip(a["tokens"], b["tokens"]), 1):
        if x != y:
            return pos
    return None


def compare(case, control, trial):
    """Consume both captures together, before discarding private logits."""
    for arm in (control, trial):
        require(
            arm["fixture"] == digest(case) and arm["logits"].shape == (STEPS, VOCAB),
            "Fixture or vocabulary mismatch",
        )
        require(
            (arm["correct"] is None if case["answer"] is None else type(arm["correct"]) is bool),
            "Missing answer grade",
        )
    row = distributions(control["logits"], trial["logits"], case["teacher"])
    first = differences(control, trial, cap=free_cap(case))
    for arm in (control, trial):
        require(
            len(arm["scores"]) == len(arm["tokens"])
            and all(type(x) in (int, float) and math.isfinite(x) and x <= 0 for x in arm["scores"]),
            "Invalid free scores",
        )
    common = len(control["tokens"]) if first is None else first - 1
    free_max = max((abs(control["scores"][i] - trial["scores"][i]) for i in range(common)), default=0.0)
    if case["id"][0] == "calibration":
        import torch

        require(
            torch.equal(control["logits"], trial["logits"])
            and first is None
            and free_max == 0
            and control["correct"] == trial["correct"],
            "Unstable reference controls",
        )
    row.update(
        fixture=digest(case),
        first=first,
        free_max=free_max,
        reference_correct=control["correct"],
        trial_correct=trial["correct"],
        reference_stop=control["finish"],
        trial_stop=trial["finish"],
    )
    row["within"] = within_limits(row)
    return row


def within_limits(row):
    """Apply the same fixed budgets during capture and receipt review."""
    s = summary([row])
    return (
        s["mean_kl"] <= 1e-4
        and s["max_kl"] <= 1e-3
        and s["top10"] >= 0.98
        and s["min_hits"] >= 8
        and s["maximum"] <= 0.10
        and s["winner_max"] <= 0.10
        and abs(s["perplexity_change"]) <= 0.005
        and not s["high"]
        and row["first"] is None
        and row["free_max"] <= 0.10
        and row["reference_stop"] == row["trial_stop"]
        and row["reference_correct"] == row["trial_correct"]
    )


def check_candidate(revision):
    require(
        isinstance(revision, str) and re.fullmatch("[0-9a-f]{40}", revision) is not None,
        "Expected full candidate revision",
    )


def inventory(cases, split):
    """Check all prompt IDs before exposing any candidate results."""
    expected = {(name, i) for name in SLICES for i in range(SIZES[split])}
    require(cases.keys() == expected, "Incomplete Nano fixture inventory")
    require(len({c.get("protocol") for c in cases.values()}) == 1, "Mixed quality protocols")
    first = cases[SLICES[0], 0]
    if "candidate" in first:
        require(first.get("protocol") == ANSWER_PROTOCOL, "Candidate draw requires answer protocol")
        check_candidate(first["candidate"])
    seen = set()
    hashes = []
    for name, i in sorted(expected):
        case = cases[name, i]
        require(
            ("candidate" in case) == ("candidate" in first)
            and case.get("candidate") == first.get("candidate"),
            "Mixed candidate draws",
        )
        prompt = digest(case["prompt"])
        require(prompt not in seen and case["id"] == [split, name, i], "Repeated or wrong fixture")
        seen.add(prompt)
        require(
            len(case["teacher"]) == STEPS and all(type(t) is int and 0 <= t < VOCAB for t in case["teacher"]),
            "Invalid teacher labels",
        )
        if free_cap(case) != CAP:
            require(
                16 < len(case["prompt"]) <= 4096 - free_cap(case)
                and (name != "retrieval" or len(case["prompt"]) == 4096 - RETRIEVAL_CAP),
                "Invalid answer protocol context",
            )
        hashes.append(digest(case))
    return digest(hashes)


def prompt_errors(rows):
    """Standard errors across whole prompts. No within-history independence assumption."""

    def se(values):
        return stdev(values) / math.sqrt(len(rows))

    return dict(
        mean_kl=se(mean(r["kl"]) for r in rows),
        top10=se(mean(r["overlap"]) / 10 for r in rows),
        log_perplexity_ratio=se(mean(r["delta_nll"]) for r in rows),
    )


def evaluate(cases, run_pair, *, split, expected_inventory):
    """No pooling or resampling positions. A single failed prompt blocks the slice."""
    require(inventory(cases, split) == expected_inventory, "Fixture inventory drift")
    records = {}
    for name in SLICES:
        for i in range(SIZES[split]):
            case = cases[name, i]
            identity = digest(case)
            arms = run_pair(case)
            require(digest(case) == identity, "Fixture mutated during comparison")
            records[name, i] = compare(case, *arms)
    return review(cases, records, split=split, expected_inventory=expected_inventory)


def check_record(case, row):
    """Recheck the witnesses that survive serialization of the paired comparison."""

    def number(x):
        return type(x) in (float, int) and math.isfinite(x)

    require(row["fixture"] == digest(case), "Misplaced measurement")
    for key in ("kl", "overlap", "delta_nll", "reference_nll", "trial_nll", "winner_error"):
        require(len(row[key]) == STEPS and all(number(v) for v in row[key]), "Incomplete teacher measurement")
    require(
        all(type(hits) is int and 0 <= hits <= 10 for hits in row["overlap"])
        and all(min(row[k]) >= 0 for k in ("kl", "winner_error", "reference_nll", "trial_nll"))
        and all(
            b - a == delta
            for a, b, delta in zip(row["reference_nll"], row["trial_nll"], row["delta_nll"], strict=True)
        ),
        "Inconsistent teacher statistics",
    )
    # JSON object keys become strings. Retain one-based positions without aliases.
    flips = row["flips"]
    positions = {str(j) for j in range(1, STEPS + 1)}
    require(
        isinstance(flips, dict)
        and len({str(i) for i in flips}) == len(flips)
        and all(str(i) in positions for i in flips)
        and all(number(m) and m >= 0 for m in flips.values())
        and type(row["high"]) is type(row["near"]) is int
        and row["high"] == sum(m >= MARGIN for m in flips.values())
        and row["near"] == len(flips) - row["high"],
        "Inconsistent flip margins",
    )
    first = row["first"]
    require(
        (first is None or (type(first) is int and 1 <= first <= free_cap(case)))
        and number(row["free_max"])
        and row["free_max"] >= 0
        and all(row[f"{arm}_stop"] in ("stop", "length") for arm in ("reference", "trial"))
        and all(
            (v is None if case["answer"] is None else type(v) is bool)
            for v in (row["reference_correct"], row["trial_correct"])
        ),
        "Invalid generation evidence",
    )
    require(row["within"] is within_limits(row), "Stale prompt decision")


def review(cases, records, *, split, expected_inventory):
    """Pool per-prompt measurements only after every fixed case has run exactly once."""
    require(inventory(cases, split) == expected_inventory, "Fixture inventory drift")
    require(records.keys() == cases.keys(), "Incomplete comparison")
    n = SIZES[split]
    minimum = ANSWER_MINIMUM[split] if free_cap(cases[SLICES[0], 0]) == ANSWER_CAP else 1
    result = {}
    for name in SLICES:
        rows = [records[name, i] for i in range(n)]
        for i, row in enumerate(rows):
            check_record(cases[name, i], row)
        stats = summary(rows)
        failures = [i for i, row in enumerate(rows) if not row["within"]]
        stops = sum(r["reference_stop"] == "stop" for r in rows)
        # Score the natural reference answer separately from pairwise agreement.
        covered = sum(
            r["reference_stop"] == "stop" and (name == "prose" or r["reference_correct"] is True)
            for r in rows
        )
        result[name] = dict(
            **stats,
            prompt_standard_errors=prompt_errors(rows),
            teacher_flip_margins={str(i): r["flips"] for i, r in enumerate(rows) if r["flips"]},
            worst_positions={
                metric: max(
                    (abs(value), i, j) for i, r in enumerate(rows) for j, value in enumerate(r[metric], 1)
                )
                for metric in ("kl", "delta_nll", "winner_error")
            },
            fixtures=digest([r["fixture"] for r in rows]),
            positions=n * STEPS,
            failures=failures,
            stops=stops,
            covered_natural_answers=covered,
            minimum_coverage=minimum,
            coverage_pass=covered >= minimum,
            shared_errors=[
                i
                for i, r in enumerate(rows)
                if r["reference_correct"] is False and r["trial_correct"] is False
            ],
            reference_correct=sum(r["reference_correct"] is True for r in rows) if name != "prose" else None,
            trial_correct=sum(r["trial_correct"] is True for r in rows) if name != "prose" else None,
            max_common_free_score_gap=max(r["free_max"] for r in rows),
            candidate_stops=sum(r["trial_stop"] == "stop" for r in rows),
            first_changes={str(i): r["first"] for i, r in enumerate(rows) if r["first"]},
            zero_failure_upper=None if failures else 1 - (0.05 / len(SLICES)) ** (1 / n),
            within=not failures and stats["p99"] <= 0.05 and stats["near"] <= n * STEPS * 0.001,
        )
    return dict(
        split=split,
        inventory=expected_inventory,
        slices=result,
        distribution_and_generation_pass=(
            split == "heldout"
            and all(r["within"] for r in result.values())
            and all(r["coverage_pass"] for r in result.values())
        ),
    )


def route_check(scores, ids):
    """Check one router dispatch given post-sigmoid, bias-adjusted scores."""
    import torch

    require(
        scores.ndim == 2
        and scores.shape[1] == 512
        and len(scores) > 0
        and scores.dtype == torch.float32
        and torch.isfinite(scores).all()
        and ids.shape == (len(scores), 10)
        and ids.dtype in (torch.int32, torch.int64),
        "Malformed router dispatch",
    )
    order = scores.argsort(dim=1, descending=True, stable=True)
    require(torch.equal(ids, order[:, :10]), "Incorrect expert dispatch or tie order")
    boundary = scores.gather(1, order[:, 9:11])
    return boundary[:, 0] - boundary[:, 1]


def dispatch(logits, bias, ids, gains, mixed):
    """Check the inputs to TP1 partial() independently on the pinned AVX2 CPU."""
    import torch

    require(
        logits.device.type == "cpu"
        and logits.dtype == torch.float32
        and logits.ndim == 2
        and logits.shape[1] == 512
        and bias.shape == (512,)
        and torch.isfinite(logits).all()
        and mixed.shape == (len(logits), 768)
        and mixed.dtype == torch.bfloat16
        and torch.isfinite(mixed).all(),
        "Invalid expert capture",
    )
    scores = logits.sigmoid()
    gap = route_check(scores + bias.float(), ids)
    selected = scores.gather(1, ids.long())
    expected = selected / selected.sum(-1, keepdim=True) * 3.16
    require(
        gains.dtype == torch.float32 and torch.isfinite(gains).all() and torch.equal(gains, expected),
        "Incorrect expert gains",
    )
    return dict(ids=ids, gains=gains, gap=gap, mixed=mixed)


def route_comparison(left, right, count):
    """Compare equal histories in logical input order, independent of chunk sizes."""
    from vllm_cdna2.models.mistral5_nano.layout import layers

    expected = {i for i, _, moe in layers() if moe}
    require(count > 0 and left.keys() == right.keys() == expected, "Missing expert layer")
    report = {}
    for field in ("ids", "gains", "mixed"):
        first = None
        total = 0
        for layer in sorted(expected):
            a, b = left[layer], right[layer]
            require(
                a[field].shape == b[field].shape
                and len(a[field]) == count
                and a["gap"].shape == b["gap"].shape == (count,),
                "Wrong expert history length",
            )
            changed = (a[field] != b[field]).any(-1).nonzero().flatten()
            total += len(changed)
            if len(changed):
                i = int(changed[0])
                mismatch = (i + 1, layer, float(a["gap"][i]), float(b["gap"][i]))
                first = mismatch if first is None else min(first, mismatch)
        report[field] = dict(rows=total, first=first)
    return report
