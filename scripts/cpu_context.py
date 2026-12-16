"""Offline 256K fixed-target manifest and redacted checks. Never starts a model."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

from cdna2 import oracle, serve
from cdna2.io import canonical, digest
from cdna2.mini_frames import EOS
from scripts.mi210 import long_cache, prefill_scan

HISTORY, SUFFIX, ALIGN, INTERVAL = 262144, 512, 64, 16384
FIRST = HISTORY + SUFFIX
SITES = ("measured", "parity")
PROFILES = {"bf16-32": (32, "bfloat16"), "bf16-64": (64, "bfloat16"), "int8-64": (64, "int8-full")}
SCORE = dict(kind="teacher_forced", units="natural_log", normalization="full_unpadded_vocabulary",
             stage="after_softcap_before_sampling", logprobs_mode="raw_logprobs", dtype="float32",
             prompt_logprob_start=FIRST - 1,
             skip_reading_prefix_cache=False, max_tokens=1, temperature=0, seed=7)
# The first repeat follows the intervening fresh suffixes. Reset before each cold request.
SCHEDULE = (("amber", "cold"), ("cobalt", "reuse"), ("jade", "reuse"), ("amber", "repeat"),
            ("cobalt", "cold"), ("amber", "reuse"), ("jade", "cold"))


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def checksum(value):
    return isinstance(value, str) and bool(re.fullmatch("[0-9a-f]{64}", value))


def valid(ids, length):
    vocab = oracle.vocab_size()
    return isinstance(ids, list) and len(ids) == length and all(type(i) is int and 0 <= i < vocab for i in ids)


def fixed_rows(prompt, targets):
    """Incrementally hash canonical ID arrays including all preceding fixed targets."""
    need(valid(prompt, FIRST) and isinstance(targets, list) and 1 <= len(targets) < 256
         and valid(targets, len(targets)) and EOS not in targets[:-1], "invalid prompt or targets")
    state = hashlib.sha256(canonical(prompt)[:-1].encode())
    rows = []
    for i, token in enumerate(targets):
        prefix = state.copy()
        prefix.update(b"]")
        rows.append(dict(position=FIRST+i, prefix_sha256=prefix.hexdigest(), target_sha256=digest(token)))
        state.update(f",{token}".encode())
    return rows


def capture_rows(prompt_token_ids, prompt_logprob_start, prompt_logprob_token_ids, prompt_token_id_logprobs):
    """Reduce an engine's private [targets, 1] prompt scores to bound per-position records."""
    need(type(prompt_logprob_start) is int and prompt_logprob_start == FIRST - 1, "wrong causal start")
    need(isinstance(prompt_token_ids, list), "expected observed prompt IDs")
    targets = prompt_token_ids[FIRST:]
    rows = fixed_rows(prompt_token_ids[:FIRST], targets)
    need(digest(prompt_logprob_token_ids) == digest([[i] for i in targets]), "wrong scored targets")
    for row, values in zip(rows, prompt_token_id_logprobs, strict=True):
        need(isinstance(values, list) and len(values) == 1, "wrong score dimensions")
        check_score(values[0], f"position {row['position']}")
        row["logprob"] = values[0]
    return rows


def check_score(value, where):
    need(type(value) in (int, float) and math.isfinite(value) and value <= 0, where + " invalid target score")


def site_plan(effective, profile):
    need(profile in PROFILES, "unknown 256K KV layout")
    align, kv = PROFILES[profile]
    # The final prompt row must be computed even when fixed targets are appended.
    hits = dict(cold=0, reuse=HISTORY, repeat=(FIRST-1)//align*align)
    turns = [dict(step=i, case=name, phase=phase, reset_required=phase == "cold", expected_hits=hits[phase])
             for i, (name, phase) in enumerate(SCHEDULE)]
    return dict(effective=dict(effective, alignment=align, kv=kv), turns=turns)


def plan(inputs, budget, measured, parity, *, profiles=None):
    need(checksum(measured) and checksum(parity) and measured != parity, "expected two distinct builds")
    trial = dict(runtime="plugin", checkpoint="/model", tp=1, prefix_cache=True, api_validation=True,
                 mode="decode-graph", chunk_budget=budget, max_seqs=1)
    command = long_cache.command(trial, long_cache.CONTEXT, INTERVAL)
    need(budget in prefill_scan.BUDGETS, "use a tested short-scan budget")
    history = inputs["history"]
    branches = inputs["branches"]
    need(valid(history, HISTORY) and HISTORY % INTERVAL == 0 and set(branches) == set(long_cache.NEEDLES),
         "wrong common history or branches")
    cases = {}
    initial = set()
    for name in long_cache.NEEDLES:
        suffix, targets = branches[name]["suffix"], branches[name]["targets"]
        need(valid(suffix, SUFFIX) and suffix[0] not in initial, "overlapping or invalid suffix")
        initial.add(suffix[0])
        prompt = history + suffix
        rows = fixed_rows(prompt, targets)
        cases[name] = dict(prompt_sha256=rows[0]["prefix_sha256"], suffix_sha256=digest(suffix),
                           input_sha256=digest(prompt + targets), input_tokens=FIRST + len(targets), rows=rows)
    effective = dict(max_model_len=long_cache.CONTEXT, chunk_budget=budget, tp=1, max_seqs=1,
                     alignment=ALIGN, retention=INTERVAL, prefix_cache=True, kv="bfloat16", method="none",
                     mode=trial["mode"], command_sha256=digest(command), **oracle.recipe())
    result = dict(diagnostic=True, execution_authorized=False, history_sha256=digest(history),
                  builds=dict(measured=measured, parity=parity), score=dict(SCORE, vocab=oracle.vocab_size()),
                  cases=cases)
    if profiles is None:
        # Preserve historical BF16 manifest hashes and evidence.
        return dict(result, schema_version=1, **site_plan(effective, "bf16-64"))
    need(len(profiles) == 2 and profiles[0] in ("bf16-32", "bf16-64")
         and (profiles[1] != "int8-64" or profiles[0] == "bf16-32"), "invalid 256K control pair")
    return dict(result, schema_version=2, sites={
        name:site_plan(effective, profile) for name,profile in zip(SITES, profiles, strict=True)})


def validate_site(manifest, site, capture):
    need(capture["site"] == site and capture["build_sha256"] == manifest["builds"][site], site + " wrong build")
    need(checksum(capture["start_sha256"]), site + " invalid start")
    cache = capture["cache"]
    arm = manifest["sites"][site] if manifest["schema_version"] == 2 else manifest
    effective = arm["effective"]
    need(digest(capture["effective"]) == digest(effective)
         and cache["enable_prefix_caching"] is True and cache["prefix_cache_retention_interval"] == INTERVAL
         and type(cache["kv_cache_size_tokens"]) is int and cache["kv_cache_size_tokens"] >= long_cache.CONTEXT
         and serve.mini_cache_alignment(cache) == effective["alignment"], site + " wrong profile or cache alignment")
    if manifest["schema_version"] == 2:
        # Cross-check the live page sizes even when EngineCore reports an explicit hit boundary.
        local, full = cache.get("block_size"), cache.get("effective_attention_block_size")
        need(type(local) is int and local in (16, 32) and type(full) is int
             and full == effective["alignment"] and local <= full, site + " wrong page geometry")
        if effective["kv"] == "int8-full":
            need(local == 32 and cache.get("int8_full_attention") is True, site + " missing INT8 dispatch")
        else:
            need(cache.get("int8_full_attention", False) is False, site + " unexpected INT8 dispatch")
    need(digest(capture["score"]) == digest(manifest["score"]), site + " score definition changed")
    observations = {}
    for turn, got in zip(arm["turns"], capture["turns"], strict=True):
        case, phase = turn["case"], turn["phase"]
        where = f"{site} step {turn['step']}"
        expected = manifest["cases"][case]
        need(type(got["step"]) is int and got["step"] == turn["step"] and got["case"] == case
             and got["phase"] == phase, where + " wrong turn")
        need(got["reset_success"] is (True if turn["reset_required"] else None), where + " reset")
        need(type(got["cached_tokens"]) is int and got["cached_tokens"] == turn["expected_hits"],
             where + " wrong cache hit count")
        need(type(got["input_tokens"]) is int and got["input_tokens"] == expected["input_tokens"]
             and got["input_sha256"] == expected["input_sha256"], where + " changed forced input")
        values = []
        for i, row in enumerate(expected["rows"]):
            pos = f"{where} position {row['position']}"
            need(i < len(got["rows"]), pos + " missing target")
            actual = got["rows"][i]
            for key in ("position", "prefix_sha256", "target_sha256"):
                need(type(actual.get(key)) is type(row[key]) and actual[key] == row[key], pos + " wrong " + key)
            check_score(actual.get("logprob"), pos)
            values.append(actual["logprob"])
        need(len(got["rows"]) == len(values), where + " extra target")
        observations[case, phase] = values
    return observations


def difference(case, left, right, a, b):
    # Both complete vectors have already been checked against the same ordered prefix and target digests.
    deltas = [abs(x-y) for x, y in zip(a, b, strict=True)]
    first = next((FIRST+i for i, gap in enumerate(deltas) if gap), None)
    return dict(case=case, left=left, right=right, targets=len(deltas), first_position=first,
                max_abs_logprob_difference=max(deltas))


def compare(manifest, evidence):
    need(evidence["manifest_sha256"] == digest(manifest), "manifest changed")
    values, within, across = {}, [], []
    starts = set()
    for site, capture in zip(SITES, evidence["captures"], strict=True):
        values[site] = validate_site(manifest, site, capture)
        need(capture["start_sha256"] not in starts, "reused launch identity")
        starts.add(capture["start_sha256"])
        for case, phase in SCHEDULE:
            if phase != "cold":
                within.append(difference(case, site + "/cold", site + "/" + phase,
                                         values[site][case, "cold"], values[site][case, phase]))
    for case, phase in SCHEDULE:
        across.append(difference(case, "measured/" + phase, "parity/" + phase,
                                 values["measured"][case, phase], values["parity"][case, phase]))
    first = next((x for x in within + across if x["first_position"] is not None), None)
    return dict(status="score_difference" if first else "scores_equal", qualified=False,
                first_difference=first, within_build=within, across_build=across)


def historical(audit):
    """Recheck the two earlier redacted timing and retrieval summaries without assigning score parity."""
    reports = [audit["time256"], audit["parity256"]]
    for parity, r in zip((False, True), reports):
        need(r["diagnostic"] is True and r["admitted"] is True and r["parity"] is parity
             and r["length"] == long_cache.CONTEXT and r["retention"] == INTERVAL and r["alignment"] == ALIGN
             and r["graph_replay_verified"] is True and r["full_graph_counts"]["1"] >= 2
             and checksum(r["build_sha256"]), "wrong historical profile")
        for i, t in zip(range(14), r["timings"], strict=True):
            need(t["repetition"] == i and t["phase"] == ("startup" if not i else "warmup" if i < 4 else "measured")
                 and t["generated"] == 256 and t["passed"] is True
                 and t["cached_tokens"] == t["expected_hits"] == (HISTORY if i else 0), "timing summary")
        for i, (t, label) in enumerate(zip(r["checks"], (*long_cache.NEEDLES, "amber"), strict=True)):
            need(t["case"] == label and t["passed"] is True and t["raw_finish"] == "stop" and t["eos"] is True
                 and t["malformed"] is False and 0 < t["generated"] <= 256
                 and t["cached_tokens"] == t["expected_hits"] == ((FIRST-1)//ALIGN*ALIGN if i == 3 else HISTORY),
                 "lookup summary")
        a, b = r["checks"][0], r["checks"][-1]
        need(a["prompt_sha256"] == b["prompt_sha256"] and a["generated_sha256"] == b["generated_sha256"]
             and a["generated"] == b["generated"] and b["token_match"] is True and b["max_difference"] == 0,
             "historical same-build repeat")
    need(reports[0]["build_sha256"] != reports[1]["build_sha256"], "same build")
    groups = [r["timings"] + r["checks"] for r in reports]
    for rows in groups:
        need(len({r["prompt_sha256"] for r in rows}) == 17 and all(r["prompt_tokens"] == FIRST
             and checksum(r["prompt_sha256"]) and checksum(r["generated_sha256"]) for r in rows), "historical IDs")
    need(all(x["prompt_sha256"] == y["prompt_sha256"] for x, y in zip(*groups)), "historical prompt changed")
    changed = sum(x["generated_sha256"] != y["generated_sha256"] for x, y in zip(*groups))
    return dict(status="historical_only", qualified=False, same_prompt_pairs=18, different_outputs=changed,
                correct_lookups_per_build=4, fixed_target_scores=None, first_different_token=None)


def unique(pairs):
    obj = dict(pairs)
    need(len(obj) == len(pairs), "duplicate key")
    return obj


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    sub.add_parser("history").add_argument("audit", type=Path)
    for action in ("plan", "compare"):
        parser = sub.add_parser(action)
        parser.add_argument("--inputs", type=Path, required=True)
        parser.add_argument("--budget", type=int, required=True)
        parser.add_argument("--measured", required=True)
        parser.add_argument("--parity", required=True)
        parser.add_argument("--profiles", nargs=2, choices=tuple(PROFILES),
                            help="Measured and parity KV layouts, in that order. Omit for legacy BF16/64.")
        if action == "compare":
            parser.add_argument("--evidence", type=Path, required=True)
    args = cli.parse_args(argv)

    def read(path):
        return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)

    try:
        if args.action == "history":
            result = historical(read(args.audit))
        else:
            result = plan(read(args.inputs), args.budget, args.measured, args.parity, profiles=args.profiles)
            if args.action == "compare":
                result = compare(result, read(args.evidence))
    except ValueError as exc:
        result = dict(status="refused", qualified=False, reason=str(exc))
    except (KeyError, TypeError, IndexError, AttributeError, OSError, OverflowError):
        result = dict(status="refused", qualified=False, reason="missing or malformed evidence")
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return int(result.get("status") in ("refused", "score_difference"))


if __name__ == "__main__":
    raise SystemExit(main())
