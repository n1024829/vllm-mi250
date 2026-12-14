"""Compare redacted Mini held-out receipts by question and limit, offline."""

import argparse
import json
from pathlib import Path

from cdna2.io import read
from scripts import cpu_responses
from scripts.mi210.held_out import need


def _groups(held, direct):
    # Reuse the original request, ordering, graph, prefix and frame checks.
    cpu_responses.compare(held=held, direct=direct)
    cpu_responses.check_hash(held["build_sha256"])
    need(held["build_sha256"] == direct["build_sha256"], "mixed builds within pair")
    groups = {"json": [], "disabled": [], "direct": []}
    prompts, outputs = {}, {}
    for report in (held, direct):
        count = report["full_graph_counts"]["1"]
        need(type(count) is int and count >= 2, "missing FULL replay")
        for row in report["checks"]:
            need(type(row["max_tokens"]) is int and type(row["prompt_tokens"]) is int
                 and row["prompt_tokens"] > 0, "invalid token counts")
            kind = "direct" if report is direct else (
                "json" if row["case"].startswith("json-") else "disabled")
            key = kind, row["case"]
            signature = row["prompt_sha256"], row["prompt_tokens"]
            need(prompts.setdefault(key, signature) == signature, "changed prompt")
            # One identical output for one question cannot earn two content scores.
            outcome = (row["generated"], row["raw_finish"], row["complete"], row["passed"],
                       row.get("exact"), row["raw_calls"], row["parsed_calls"], row["visible_chars"])
            need(outputs.setdefault((key, row["generated_sha256"]), outcome) == outcome,
                 "contradictory identical output")
            groups[kind].append(row)
    need(len({p for p, _ in prompts.values()}) == len(prompts), "reused rendered prompt")
    return groups


def _counts(kind, rows):
    # A failed frame has no standalone symbol/JSON score in these receipts.
    finished = [r for r in rows if r["complete"]]
    metric = {"json": "correct_json", "disabled": "symbol_present", "direct": "exact_symbol"}[kind]
    return dict(requests=len(rows), zero_calls=sum(r["raw_calls"] == r["parsed_calls"] == 0 for r in rows),
                complete=len(finished), unscored=len(rows) - len(finished),
                **{metric: sum(r["exact" if kind == "direct" else "passed"] for r in finished)})


def compare(held, direct, *, prior=None):
    """A descriptive comparison. Neither semantic grading nor build qualification."""
    current = _groups(held, direct)
    result = dict(diagnostic=True, semantic_reviewed=False, groups={})
    if prior is not None:
        previous = _groups(*prior)
        result["same_build_as_prior"] = held["build_sha256"] == prior[0]["build_sha256"]
    for kind, rows in current.items():
        summary = _counts(kind, rows)
        grade = "exact" if kind == "direct" else "passed"
        cases = {r["case"] for r in rows}
        summary["distinct_questions"] = len(cases)
        summary["questions_passing_all_limits"] = sum(
            all(r["complete"] and r[grade] for r in rows if r["case"] == case) for case in cases)
        summary["by_limit"] = []
        earlier = []
        for limit in sorted({r["max_tokens"] for r in rows}):
            subset = [r for r in rows if r["max_tokens"] == limit]
            counts = dict(limit=limit, **_counts(kind, subset))
            if earlier:
                # The held-out validator locks each limit to the same ordered cases.
                pairs = list(zip(earlier, subset, strict=True))
                counts["changed_outputs"] = sum(
                    a["generated_sha256"] != b["generated_sha256"] for a, b in pairs)
                counts["changed_grade_when_both_complete"] = sum(
                    a[grade] != b[grade] for a, b in pairs if a["complete"] and b["complete"])
            earlier = subset
            if prior is not None:
                old = [r for r in previous[kind] if r["max_tokens"] == limit]
                for a, b in zip(old, subset, strict=True):
                    need(all(a[k] == b[k] for k in ("request_sha256", "prompt_sha256", "prompt_tokens")),
                         "different input across runs")
                counts["prior"] = _counts(kind, old)
                counts["matched_prior_outputs"] = sum(
                    a["generated_sha256"] == b["generated_sha256"] for a, b in zip(old, subset, strict=True))
            summary["by_limit"].append(counts)
        result["groups"][kind] = summary
    return result


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--held-out", type=Path, required=True)
    cli.add_argument("--direct", type=Path, required=True)
    cli.add_argument("--history", type=Path, help="Optional 13 December redacted audit directory")
    args = cli.parse_args(argv)
    try:
        prior = None if args.history is None else (
            read(args.history / "long/audit.json")["heldout"],
            read(args.history / "focus/audit.json")["symbols"])
        result = compare(read(args.held_out), read(args.direct), prior=prior)
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError, OverflowError):
        cli.error("invalid or unreadable paired receipts")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
