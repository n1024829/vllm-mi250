"""Compare Mini's redacted receipts offline. Only the five originals have a decision."""

import argparse
import json
import math
from pathlib import Path
import re

from cdna2.io import digest, read
from cdna2.mini_frames import END, MODEL, THINK
from inkling_helpers import mini_probe as probe, mini_response as response
from inkling_helpers.mini_cases import ANSWERS, ARMS, CONTROLS, MARKERS, fixtures
from inkling_helpers.mini_probe import LOCKS, need
from scripts.mi210 import held_out


SERVERS = [(mode, cache) for mode in ("eager", "decode-graph") for cache in (False, True)]
STATES = ("between", "role", "thinking", "text", "call", "ended")


def count(value):
    return type(value) is int and value >= 0


def check_hash(value):
    need(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "invalid digest")


def observed(row, r):
    """Project only typed public measurements. Never copy arbitrary receipt fields."""
    for key in ("generated", "reasoning_count", "raw_calls", "parsed_calls", "visible_chars"):
        need(count(r[key]), "invalid count")
        row[key] = r[key]
    for key in ("complete", "malformed", "eos", "reasoning_agrees", "symbol", "exact",
                "passed", "token_match", "ended_at_budget", "reopened"):
        if key in r:
            need(r[key] is None or type(r[key]) is bool, "invalid flag")
            row[key] = r[key]
    for key in ("thinking_blocks", "longest_block", "boundary", "first_thinking_end", "first_text"):
        if key in r:
            need(r[key] is None or count(r[key]), "invalid offset")
            row[key] = r[key]
    n = row["generated"]
    finish = r["raw_finish"]
    need(0 < n <= row["max_tokens"] and row["reasoning_count"] <= n and
         finish in ("stop", "length", "tool_calls") and (finish != "length" or n == row["max_tokens"]),
         "invalid stop or length")
    need(type(r["complete"]) is type(r["eos"]) is bool and r.get("state") in (*STATES, None),
         "invalid completion")
    check_hash(r["generated_sha256"])
    row.update(raw_finish=finish, state=r.get("state"), exhausted=finish == "length",
               final_eos=n-1 if r["eos"] else None)
    if "thinking_blocks" in r:
        need(count(r["thinking_blocks"]) and r["thinking_blocks"] <= n, "invalid block count")
        for key in ("first_text", "first_thinking_end"):
            need(r[key] is None or r[key] < n, "invalid marker offset")
        reopened = r["thinking_blocks"] > 1
        need(r.get("reopened", reopened) is reopened, "inconsistent reopening")
        row["reopened"] = reopened
    # A well-formed multi-token frame can only reach EOS immediately after END.
    # The probe's explicit marker list is checked separately below.
    if n >= 2 and r["eos"] and r.get("malformed") is False:
        row["final_end"] = n-2
    if r["complete"]:
        need(n >= 2 and finish == "stop" and r["eos"] and r["malformed"] is False
             and r.get("state", "ended") == "ended" and r.get("reasoning_agrees", True) is True
             and row["raw_calls"] == row["parsed_calls"] == int(row["case"] == "tool/named")
             and (row["case"] == "tool/named" or row["visible_chars"]), "false completion")


def outcome(row):
    """A valid no-call answer can omit a symbol. Intent isn't in the receipt."""
    if "generated" not in row:
        return "unavailable"
    if row["raw_calls"] is not None:
        if row["raw_calls"] != row["parsed_calls"]:
            return "call-mismatch"
        if row["raw_calls"] != int(row["case"] == "tool/named"):
            return "missing-call" if not row["raw_calls"] else "unexpected-call"
    if row["exhausted"]:
        return "length"
    if row["raw_finish"] != "stop":
        return "wrong-stop"
    if not row["frame_closed"]:
        return "invalid-frame"
    if row.get("reasoning_agrees") is False:
        return "reasoning-mismatch"
    if not row["visible_chars"] and row["case"] != "tool/named":
        return "no-visible-text"
    if not row["complete"]:
        return "failed-check"
    if row.get("exact") is False:
        return "inexact-direct" if row["symbol"] else "incorrect-direct"
    if row.get("symbol") is False:
        return "no-call-symbol-absent"
    if row.get("content_ok") is False:
        return "incorrect-content"
    return "complete"


def markers(row, r):
    """Use actual generated offsets, excluding the input header on continuations."""
    n = r["generated"]
    positions = r["markers"]
    need(positions and all(count(i) and i < n and label in MARKERS.values() for i, label in positions)
         and all(a[0] < b[0] for a, b in zip(positions, positions[1:])), "invalid markers")
    indexed = dict(positions)
    need((indexed.get(n-1) == "eos") == r["eos"] and
         list(indexed.values()).count("call") == r["raw_calls"], "inconsistent markers")
    if r["arm"] != "answer-first":
        need(indexed.get(0) == "model" or r["malformed"], "missing model marker")
    blocks = []
    for j, (start, label) in enumerate(positions):
        if label == "thinking":
            end = next((i for i, kind in positions[j+1:] if kind in ("end", "eos")), n)
            blocks.append((start+1, end))
    if not r["malformed"]:
        need(sum(end-start for start, end in blocks) == r["reasoning_count"], "missing thinking marker")
        if r["visible_chars"] and r["arm"] != "answer-first":
            need("text" in indexed.values(), "missing text marker")
    row.update(thinking_blocks=len(blocks), reopened=len(blocks) > 1,
               longest_block=max((end-start for start, end in blocks), default=0),
               first_thinking_end=next((end for _, end in blocks if indexed.get(end) == "end"), None),
               first_text=next((i for i, label in positions if label == "text"), None),
               final_end=n-2 if r["eos"] and indexed.get(n-2) == "end" else None)
    return blocks


def check_budget(row, r, body, original, blocks):
    key, cap = row["case"], row["thinking_token_budget"]
    lock = LOCKS[key + "/original"]
    need(r["diagnostic"] is True and r["case"] == key and type(r["thinking_token_budget"]) is int
         and r["thinking_token_budget"] == cap and r["request_sha256"] == digest(body)
         and r["max_tokens"] == lock["budget"] and r["prompt_sha256"] == lock["prompt"]
         and r["prompt_tokens"] == lock["count"] and r["original_sha256"] == original["generated_sha256"],
         "changed or reordered budget")
    observed(row, r)
    boundary = row["expected_boundary"]
    prefix = original["generated"] if boundary is None else boundary
    need(r["boundary"] == boundary and type(r["token_match"]) is bool and r["state"] in STATES
         and (type(r["symbol"]) is bool if key == "tool/none" else r["symbol"] is None),
         "budget comparison")
    if boundary is None:
        same = r["generated_sha256"] == original["generated_sha256"]
        need(r["ended_at_budget"] is None and r["token_match"] is same, "unforced output mismatch")
    else:
        need(type(r["ended_at_budget"]) is bool and (not r["token_match"] or r["generated"] >= prefix)
             and (not r["ended_at_budget"] or r["generated"] > boundary), "invalid intervention")
        if r["token_match"] and blocks[0][0] + cap == boundary:
            need(r["ended_at_budget"] == (r["first_thinking_end"] == boundary), "missing intervention END")
    need(count(r["longest_block"]) and r["longest_block"] <= r["reasoning_count"]
         <= r["thinking_blocks"] * r["longest_block"] and type(r["reopened"]) is bool
         and type(r["elapsed"]) in (int, float) and math.isfinite(r["elapsed"]) and r["elapsed"] > 0,
         "invalid budget measurements")
    row.update(prefix_tokens=prefix, prefix_basis="original" if boundary is None else "before-intervention",
               elapsed=r["elapsed"], within_allowance=r["longest_block"] <= cap)
    if cap == 0:
        # Reopening alone is not a failure. Test the *entire* redacted output,
        # including a partial final header, against the empty-frame sequence.
        n = row["generated"]
        loop = ([MODEL, THINK, END] * ((n + 2) // 3))[:n]
        row["empty_thinking_loop"] = row["exhausted"] and r["generated_sha256"] == digest(loop)
        if row["empty_thinking_loop"]:
            need(not row["eos"] and not row["malformed"] and not row["complete"]
                 and row["first_text"] is None and row["first_thinking_end"] == 2
                 and row["thinking_blocks"] == loop.count(THINK)
                 and row["state"] == ("between", "role", "thinking")[n % 3]
                 and row["reasoning_count"] == row["visible_chars"] == row["raw_calls"] == row["parsed_calls"] == 0,
                 "inconsistent empty thinking loop")
    if key == ANSWERS[0] and r["complete"]:
        row["content_ok"] = True


def reasoning_rows(add, receipt, private, mode="eager"):
    decision = "unavailable"
    checks, budgets = [], []
    if receipt is not None:
        checks = receipt["checks"]
        budgets = receipt.get("budgets", [])
        arms = ARMS if len(checks) > len(CONTROLS) else ()
        probe.check_mode(receipt, mode, private)
        if "budgets" in receipt:
            need(isinstance(budgets, list) and not arms and receipt["scores"] == []
                 and "cutoffs" not in receipt, "mixed plans")
        try:
            probe.verify(receipt, arms, bool(receipt["scores"]))
        except ValueError as exc:
            # verify checks integrity first, then signals a genuine control failure.
            if str(exc) != "original controls failed":
                raise
            decision = "failed"
        else:
            decision = "passed"
        if private is not None:
            need("budgets" in receipt, "missing budget series")
            probe.verify_budgets(private, receipt)
    blocks = {}
    plan = [(key, "original") for key in CONTROLS]
    plan.extend((key, arm) for arm in ARMS for key in ANSWERS)
    for i, (key, arm) in enumerate(plan):
        label = arm if arm == "original" else "probe-" + arm
        row = add(key, label, LOCKS[key + "/" + arm]["budget"], mode=mode)
        if i < len(checks):
            r = checks[i]
            observed(row, r)
            spans = markers(row, r)
            if arm == "original":
                blocks[key] = spans
            else:
                first = r["difference"]["first"]
                need(first is None or count(first["index"]), "invalid first difference")
                row["first_difference"] = None if first is None else first["index"]
            row["original_match"] = r["generated_sha256"] == probe.HISTORY[key]
            if r["complete"] and key.startswith("screening-"):
                row["content_ok"] = True

    requests = list(probe.budget_requests())
    need(len(budgets) <= len(requests), "extra budget")
    for i, (key, body) in enumerate(requests):
        cap = body["thinking_token_budget"]
        row = add(key, f"thinking-{cap}", body["max_tokens"], mode=mode, thinking_token_budget=cap)
        if key in blocks:
            # First payload position beyond the allowance, computed on the original
            # alone. This is available even before the variant has been generated.
            row["expected_boundary"] = next((start+cap for start, end in blocks[key] if start+cap < end), None)
        if i < len(budgets):
            check_budget(row, budgets[i], body, checks[CONTROLS.index(key)], blocks[key])
    return decision


def followups(add, responses):
    indexed = {}
    for report in responses:
        server = report["mode"], report["prefix_cache"]
        need(type(server[1]) is bool and server in SERVERS and server not in indexed, "invalid response server")
        response.validate(report)
        indexed[server] = report["checks"]
    requests = list(response.requests())
    for server in SERVERS:
        for i, (key, arm, body) in enumerate(requests):
            row = add(key, arm, body["max_tokens"], *server)
            if server not in indexed:
                continue
            r = indexed[server][i]
            lock = LOCKS[key + "/original"]
            direct = arm == "answer-first"
            expected = LOCKS.get(key + "/" + arm) if direct else lock
            check_hash(r["prompt_sha256"])
            need(r["prompt_tokens"] == lock["count"] + 2*direct
                 and (expected is None or r["prompt_sha256"] == expected["prompt"])
                 and (r["token_match"] is None if direct else type(r["token_match"]) is bool),
                 "changed response input")
            observed(row, r)
            if not direct:
                row.update(prefix_tokens=lock["budget"], prefix_basis="historical-cutoff")
            if key == "tool/none":
                need(type(r["symbol"]) is bool and r["passed"] is None, "missing symbol score")
            else:
                need(type(r["passed"]) is bool, "missing application score")
                if r["complete"]:
                    row["content_ok"] = r["passed"]


def held_rows(add, report, direct):
    if report is not None:
        need(report.get("direct", False) is direct and report["diagnostic"] is True
             and report.get("mode", "decode-graph") == "decode-graph"
             and report.get("prefix_cache", False) is False and report["graph_replay_verified"] is True,
             "wrong held-out profile")
        held_out.validate(report)
    checks = iter(report["checks"] if report is not None else ())
    for key, _, limits, expected in held_out.cases(direct):
        previous = None
        for limit in limits:
            label = "direct" if direct else "held-out"
            row = add(key, f"{label}-{limit}", limit, "decode-graph")
            r = next(checks, None)
            if r is None:
                continue
            observed(row, r)
            check_hash(r["prompt_sha256"])
            need(type(r["passed"]) is type(r["token_match"]) is bool, "missing held-out score")
            if previous is None:
                # The inspector initializes token_match to True for the first run.
                row["token_match"] = None
            else:
                row.update(prefix_tokens=previous["generated"], prefix_basis="previous-limit")
                if r["generated"] == previous["generated"]:
                    same = r["generated_sha256"] == previous["generated_sha256"]
                    need(r["token_match"] is same, "inconsistent output comparison")
            if r["complete"]:  # passed combines completion and content
                field = "symbol" if isinstance(expected, str) else "content_ok"
                row[field] = r["passed"]
            previous = r


def suite_failures(add, suite):
    """The historical model suite ran JSON twice per mode and tool/none only cache-off."""
    for mode, cache in SERVERS:
        data = suite.get(f"{mode}-cache{int(cache)}", {})
        for key in (ANSWERS[:1] if cache else ANSWERS):
            lock = LOCKS[key + "/original"]
            row = add(key, "model-suite", lock["budget"], mode, cache)
            if key == "tool/none":
                r = data.get("choice-none-frames.json")
                if r is None:
                    continue
                # This older frame summary lacks malformed and the parsed contract verdict.
                need(r["raw_finish"] == "length", "unexpected historical stop")
                observed(row, dict(r, complete=False))
            else:
                group = data.get("effort-none.jsonl", {})
                failed = [x for x in group.get("failed", []) if x["case"] == "screening-5"]
                if not failed:
                    continue
                r, = failed
                need(r["request_sha256"] == lock["request"] and r["prompt_sha256"] == lock["prompt"]
                     and r["limit"] == lock["budget"] and r["finish_reason"] == "length"
                     and r["tool_calls"] is False, "changed model suite")
                check_hash(r["generated_sha256"])
                exact = group["json_checks"]["screening-5"]["exact_json"]
                need(type(exact) is bool and r["completion_tokens"] == lock["budget"]
                     and count(r["reasoning_tokens"]) and count(r["visible"]) and r["ends_eos"] is False,
                     "invalid JSON cutoff")
                # Only parsed call presence is recorded here. Do not infer raw calls.
                row.update(generated=r["completion_tokens"], reasoning_count=r["reasoning_tokens"],
                           visible_chars=r["visible"], parsed_calls=0, raw_calls=None, eos=False,
                           raw_finish="length", exhausted=True, complete=False, content_ok=exact)
            row["original_match"] = r["generated_sha256"] == probe.HISTORY[key]


def compare(*, reasoning=None, responses=(), held=None, direct=None, suite=None, private=None,
            reasoning_mode="eager"):
    """One ordered table. Missing series stay empty, including a short run's unobserved tail."""
    rows = []

    def add(key, intervention, limit, mode="eager", cache=False, **fields):
        row = dict(case=key, mode=mode, prefix_cache=cache, intervention=intervention,
                   max_tokens=limit, **fields)
        rows.append(row)
        return row

    for key, body in fixtures().items():
        need(digest(body) == LOCKS[key + "/original"]["request"], "fixture drift")
    decision = reasoning_rows(add, reasoning, private, reasoning_mode)
    followups(add, responses)
    held_rows(add, held, False)
    held_rows(add, direct, True)
    suite_failures(add, suite or {})
    for row in rows:
        if "generated" in row:
            row["frame_closed"] = (row.get("final_end") is not None and row["eos"]
                                   and not row.get("malformed") and row.get("state") in (None, "ended"))
            if row.get("token_match") is not None:
                if row["generated"] < row["prefix_tokens"]:
                    need(not row["token_match"], "impossible prefix")
                    row["prefix"] = "short"
                else:
                    row["prefix"] = "match" if row["token_match"] else "changed"
        row["outcome"] = outcome(row)
    return dict(diagnostic=True, originals=decision, rows=rows)


def compare_zero(control, candidate, *, mode="eager"):
    """Compare matched receipts. The supervisor also checks both raw directories."""
    for data in (control, candidate):
        need(compare(reasoning=data, reasoning_mode=mode)["originals"] == "passed"
             and len(data["budgets"]) == len(list(probe.budget_requests())), "Incomplete zero comparison")
    positive = zeros = 0
    for group in ("checks", "budgets"):
        for old, new in zip(control[group], candidate[group], strict=True):
            need(all(old[k] == new[k] for k in ("case", "request_sha256", "prompt_sha256", "prompt_tokens")),
                 "Changed comparison input")
            if new.get("thinking_token_budget") != 0:
                need(old["complete"] and new["complete"] and all(old[k] == new[k] for k in (
                    "generated_sha256", "generated", "raw_finish", "raw_calls", "parsed_calls",
                    "reasoning_count", "visible_chars")) and old.get("symbol") == new.get("symbol"),
                    "Unchanged request regressed")
                positive += group == "budgets"
                continue
            # Suppressing THINK deliberately changes the prefix at offset 1.
            # Do not require the old forced END at offset 2.
            need(new["complete"] and new["first_text"] == 1 and new["first_thinking_end"] is None
                 and new["thinking_blocks"] == new["reasoning_count"] == 0
                 and new["ended_at_budget"] is not True
                 and new["reasoning_agrees"] is True and new["state"] == "ended"
                 and new["visible_chars"] > 0 and new["raw_calls"] == new["parsed_calls"] == 0,
                 "Zero budget did not produce a complete direct answer")
            zeros += 1
    need((positive, zeros) == (7, 2), "Wrong zero comparison coverage")
    tool, = [r for r in candidate["budgets"] if r["case"] == "tool/none" and r["thinking_token_budget"] == 0]
    return dict(diagnostic=True, count=len(CONTROLS) + positive + zeros,
                matched_controls=len(CONTROLS), matched_positive=positive, zero_completed=zeros,
                symbol=tool["symbol"])


def history(root):
    """Use only the previously redacted local summaries, never the run's scripts or logs."""
    need(root.is_dir(), "missing history directory")

    def optional(name):
        path = root / name
        return read(path) if path.is_file() else {}

    groups = optional("follow/audit.json").get("responses", {})
    responses = []
    for mode, cache in SERVERS:
        key = f"answers-{mode}-{int(cache)}"
        if key in groups:
            responses.append(dict(diagnostic=True, mode=mode, prefix_cache=cache, checks=groups[key]))
    report = compare(reasoning=optional("reasoning.json") or None, responses=responses,
                     held=optional("long/audit.json").get("heldout"),
                     direct=optional("focus/audit.json").get("symbols"), suite=optional("cases-summary-4.json"))
    # The probe combines application grading with completion. Recover the separate
    # JSON grade only when both locked requests produced the same known output.
    original = report["rows"][0]
    grades = {r["content_ok"] for r in report["rows"] if r["intervention"] == "model-suite"
              and r["case"] == ANSWERS[0] and r.get("original_match")}
    need(len(grades) <= 1, "conflicting historical JSON checks")
    if grades and original.get("original_match"):
        original.update(content_ok=grades.pop(), content_source="model-suite")
    return report


def markdown(report):
    def line(values):
        return "| " + " | ".join("-" if v is None else str(v) for v in values) + " |"

    def table(columns, rows):
        yield line(columns)
        yield line(["---"] * len(columns))
        for row in rows:
            yield line(row.get(k) for k in columns)

    yield f"Five original controls **{report['originals']}**. Offsets are zero-based. Dashes mean unknown or inapplicable."
    yield ""
    yield from table(("case mode prefix_cache intervention outcome generated max_tokens raw_finish frame_closed "
                      "final_end final_eos raw_calls parsed_calls visible_chars content_ok symbol exact prefix").split(),
                     report["rows"])
    yield ""
    yield "### Thinking and stopping"
    yield ""
    yield from table(("case intervention outcome state exhausted prefix_tokens prefix expected_boundary ended_at_budget "
                      "first_thinking_end first_text thinking_blocks reopened reasoning_count longest_block "
                      "within_allowance empty_thinking_loop elapsed").split(),
                     (r for r in report["rows"] if "thinking_token_budget" in r or r["intervention"] == "original"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, help="13 December run directory with redacted audit summaries")
    parser.add_argument("--reasoning", type=Path, help="short or full mini_probe receipt.json")
    parser.add_argument("--reasoning-mode", choices=("eager", "decode-graph"),
                        help="Expected server mode for --reasoning (default eager)")
    parser.add_argument("--verify-private", action="store_true", help="recompute short budgets from sibling private/")
    parser.add_argument("--response", type=Path, action="append", default=[], help="one mini_response receipt per server")
    parser.add_argument("--held-out", type=Path, help="held_out receipt.json")
    parser.add_argument("--direct", type=Path, help="direct-symbols receipt.json")
    parser.add_argument("--markdown", action="store_true", help="print table instead of JSON")
    args = parser.parse_args()
    if args.history and (args.reasoning or args.response or args.held_out or args.direct):
        parser.error("keep historical summaries and fresh receipts separate")
    if args.verify_private and not args.reasoning:
        parser.error("--verify-private needs --reasoning")
    if args.reasoning_mode and not args.reasoning:
        parser.error("--reasoning-mode needs --reasoning")
    try:
        report = history(args.history) if args.history else compare(
            reasoning=args.reasoning and read(args.reasoning), responses=[read(p) for p in args.response],
            reasoning_mode=args.reasoning_mode or "eager",
            held=args.held_out and read(args.held_out), direct=args.direct and read(args.direct),
            private=args.reasoning.parent if args.verify_private else None)
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError, OverflowError):
        parser.error("invalid or unreadable Mini receipt")
    print("\n".join(markdown(report)) if args.markdown else json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
