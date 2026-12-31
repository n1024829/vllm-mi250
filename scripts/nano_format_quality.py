"""Prospective offline research controls. Never authorizes a production change."""

from vllm_cdna2.io import digest
from vllm_cdna2.models.mistral5_nano import quality as q
from vllm_cdna2.models.mistral5_nano.nano_full import require

BLOCKS = 5
PROTOCOL = "nano-format-paired-v1"


def draw(candidate, block):
    q.check_candidate(candidate)
    return digest([PROTOCOL, candidate, block])[:40]


def register(candidate, blocks, exclusions, plan):
    """Pin five intact #105 answer inventories before reading any observations."""
    require(len(blocks) == BLOCKS and exclusions and plan, "Missing plan, exclusions or block")
    seen = set(exclusions)
    inventories = []
    for j, cases in enumerate(blocks):
        inventories.append(q.inventory(cases, "heldout"))
        for case in cases.values():
            require(case.get("candidate") == draw(candidate, j), "Wrong draw")
            key = digest(case["prompt"])
            require(key not in seen, "Retired, calibration or duplicate prompt")
            seen.add(key)
    return digest([PROTOCOL, candidate, plan, sorted(exclusions), inventories])


def route_pair(control, trial):
    """Check a paired router on identical prefixes before reducing trace size."""
    import torch

    def audit(arm):
        record = q.dispatch(*(arm[k] for k in ("logits", "bias", "ids", "gains", "mixed")))
        require(torch.equal(arm["executed"], record["ids"]), "Wrong expert execution")
        down = arm["down"]
        require(down.shape == (len(record["ids"]), 10, 768) and torch.isfinite(down).all(), "Bad W2 slots")
        acc = torch.zeros_like(record["mixed"], dtype=torch.float32)
        for i in range(10):
            acc += down[:, i].float() * record["gains"][:, i, None]
        require(torch.equal(acc.bfloat16(), record["mixed"]), "Wrong expert combination")
        return record

    a, b = map(audit, (control, trial))
    order = (a["ids"] != b["ids"]).any(1)
    membership = (a["ids"].sort(1).values != b["ids"].sort(1).values).any(1)
    result = dict(
        rows=len(order),
        membership=int(membership.sum()),
        reordered=int((order & ~membership).sum()),
        gaps=[float(v["gap"].min()) for v in (a, b)],
    )
    if order.any():
        i = int(order.nonzero()[0, 0])
        raise ValueError(
            f"Route divergence {result}, first row {i}, gaps {float(a['gap'][i])}, {float(b['gap'][i])}"
        )
    require(
        torch.equal(control["bias"], trial["bias"]) and torch.equal(a["gains"], b["gains"]), "Router drift"
    )
    return result


def compare(case, control, trial, *, checkpoints, expected_mask, exposure, grades, rollback):
    """Consume one pair of #105 captures with independent instrumentation."""
    import torch

    require(type(exposure) is int and exposure > 0, "Fallback only")
    require(expected_mask.dtype == torch.bool and expected_mask.numel() > 0, "Missing mask")
    require(set(checkpoints) >= {"prefill", "decode"}, "Missing state boundary")
    for arm in (control, trial, rollback):
        require(torch.equal(arm["mask"], expected_mask), "Mask drift")
        require(arm["state"].keys() == checkpoints, "Missing recurrent state")
        for key in checkpoints:
            value = arm["state"][key]
            require(
                value.numel() > 0
                and value.dtype == torch.float32
                and torch.isfinite(value).all()
                and torch.equal(value, control["state"][key]),
                "Recurrent drift",
            )
    require(
        control["routes"].keys() == trial["routes"].keys() == rollback["routes"].keys() and control["routes"],
        "Missing route coverage",
    )
    routes = {}
    for key, original in control["routes"].items():
        routes[key] = route_pair(original, trial["routes"][key])
        route_pair(original, rollback["routes"][key])
        for field in ("logits", "mixed", "down"):
            require(torch.equal(original[field], rollback["routes"][key][field]), "Stale rollback")
    require(
        torch.equal(control["logits"], rollback["logits"])
        and all(control[k] == rollback[k] for k in ("fixture", "tokens", "finish", "scores", "correct")),
        "Bad rollback",
    )
    row = q.compare(case, control, trial)
    q.check_record(case, row)
    require(len(grades) == 2 and all(type(g) is bool for g in grades), "Missing paired grades")
    for arm, grade in zip((control, trial), grades):
        require(
            arm["finish"] == "stop" and (arm["correct"] is None or arm["correct"] == grade),
            "Grade or stop mismatch",
        )
    # Keep #105's original row and verdict intact. The separate research
    # question relaxes only answer agreement and near-tied generation.
    if row["first"] is not None:
        i = row["first"] - 1
        margin = control["margins"][i]
        require(0 <= margin < q.MARGIN, "High-margin free change")
        row["first_margin"] = margin
    row.update(exposure=exposure, grades=grades, routes=routes)
    return row


def paired_bound(grades):
    """Worst-case paired loss. Ignore wins, Bonferroni over four prompt slices."""
    n = len(grades)
    require(n > 0 and all(len(g) == 2 and all(type(x) is bool for x in g) for g in grades), "Bad grades")
    losses = sum(a and not b for a, b in grades)
    wins = sum(b and not a for a, b in grades)
    shared = sum(not a and not b for a, b in grades)
    lower = (0.05 / len(q.SLICES)) ** (1 / n) - 1 if not losses else -1.0
    covered = min(sum(arm) for arm in zip(*grades))
    return dict(
        n=n,
        losses=losses,
        wins=wins,
        shared=shared,
        covered=covered,
        lower=lower,
        verdict="fail"
        if losses
        else "inconclusive"
        if lower <= -0.01 or covered * 88 < 55 * n
        else "diagnostic pass",
    )


def review(candidate, blocks, exclusions, plan, registration, records):
    require(register(candidate, blocks, exclusions, plan) == registration, "Registration changed")
    require(len(records) == BLOCKS, "Missing block")
    slices = {name: [] for name in q.SLICES}
    for cases, block in zip(blocks, records, strict=True):
        require(cases.keys() == block.keys(), "Missing pair")
        for key, case in cases.items():
            row = block[key]
            q.check_record(case, row)
            require(
                type(row["exposure"]) is int and row["exposure"] > 0 and row["routes"], "Missing exposure"
            )
            require(
                all(r["rows"] > 0 and r["membership"] == r["reordered"] == 0 for r in row["routes"].values()),
                "Route drift",
            )
            require(row["trial_stop"] == row["reference_stop"] == "stop", "Unfinished answer")
            if row["first"] is not None:
                require(0 <= row["first_margin"] < q.MARGIN, "High-margin change")
            for arm, grade in zip(("reference", "trial"), row["grades"], strict=True):
                require(row[arm + "_correct"] in (None, grade), "Grade changed")
            s = q.summary([row])
            require(
                s["mean_kl"] <= 1e-4
                and s["max_kl"] <= 1e-3
                and s["top10"] >= 0.98
                and s["min_hits"] >= 8
                and max(s["maximum"], s["winner_max"], row["free_max"]) <= 0.10
                and abs(s["perplexity_change"]) <= 0.005
                and not s["high"],
                "Distribution drift",
            )
            slices[key[0]].append(row)
    result = {}
    for name, rows in slices.items():
        stats = q.summary(rows)
        require(stats["p99"] <= 0.05 and stats["near"] <= len(rows) * q.STEPS * 0.001, "Slice tail failure")
        result[name] = dict(
            **stats,
            **paired_bound([r["grades"] for r in rows]),
            uncertainty=q.prompt_errors(rows),
            changes=[(i, r["first"]) for i, r in enumerate(rows) if r["first"]],
        )
    return result
