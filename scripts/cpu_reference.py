"""Check local Mini reference files without executing their producer or granting qualification."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

from cdna2 import oracle
from cdna2.io import canonical, read, sha
from cdna2.models import ROOT

EOS = 200006
MAX_BYTES = 16 << 20  # Per logit row or small JSON document, never the whole JSONL.
BAD_INPUT = (ValueError, TypeError, KeyError, AttributeError, IndexError, OverflowError, RecursionError, OSError)


def _unique(pairs):
    result = {}
    for k, value in pairs:
        if k in result:
            raise ValueError("Duplicate key")
        result[k] = value
    return result


def _finite(number):
    value = float(number)
    if not math.isfinite(value):
        raise ValueError("Non-finite value")
    return value


def _object(raw):
    if len(raw) > MAX_BYTES:
        raise ValueError("Size limit")
    data = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique, parse_float=_finite, parse_constant=_finite)
    if not isinstance(data, dict):
        raise ValueError("Expected object")
    return data


def _inputs(cases):
    history = read(ROOT / "configs/oracle.example.json")["cases"][:2]
    originals = {tuple(c["token_ids"]) for c in history}
    names, prompts = set(), set()
    for case in cases:
        name, ids = case["id"], case["token_ids"]
        oracle.check_ids(ids)
        if not isinstance(name, str) or not name.strip() or name in names or tuple(ids) in prompts or EOS in ids:
            raise ValueError("Invalid or repeated input")
        names.add(name)
        prompts.add(tuple(ids))
    return len(originals) == 2 and originals < prompts


def _greedy(cases, review):
    for case in cases:
        ids, continuation = case["token_ids"], case["greedy_token_ids"]
        if (not isinstance(continuation, list) or not continuation or EOS in continuation[:-1]
                or len(ids) + len(continuation) > 4096):
            return False
        oracle.check_ids([ids[-1], *continuation])
    return oracle.greedy_hash(cases) == review["greedy_sha256"]


def _unmarked(data):
    return (data.get("diagnostic", False) is False and data.get("independent", True) is True
            and not re.search(r"diagnostic|review-reference|local[-_ ]cpu", data.get("implementation", ""), re.I))


def _replay(path, cases, *, greedy):
    """Hash exactly the bytes consumed. Greedy row 1 follows the complete prompt."""
    checksum = hashlib.sha256()
    rebuilt = []
    with path.open("rb") as stream:
        for case in cases:
            ids = case["token_ids"]
            prefix = ids.copy() if greedy else ids[:1]
            targets = case["greedy_token_ids"] if greedy else ids[1:]
            scores, tops = [], []
            for pos, token in enumerate(targets, 1):
                raw = stream.readline(MAX_BYTES + 1)
                checksum.update(raw)
                row = _object(raw)
                if (row["id"] != case["id"] or type(row["position"]) is not int or row["position"] != pos
                        or row["prefix"] != prefix or any(type(i) is not int for i in row["prefix"])
                        or not isinstance(row["logits"], list) or len(row["logits"]) != oracle.vocab_size()
                        or not _unmarked(row)):
                    raise ValueError("Wrong case, position, prefix, vocabulary or diagnostic row")
                if greedy:
                    if (not all(type(x) in (int, float) and math.isfinite(x) for x in row["logits"])
                            or row["logits"].index(max(row["logits"])) != token):
                        raise ValueError("Greedy mismatch")
                else:
                    score, top = oracle.score_logits(row["logits"], token)
                    scores.append(score)
                    tops.append(top)
                prefix.append(token)
                del row
            if not greedy:
                rebuilt.append(dict(id=case["id"], token_ids=ids, target_logprobs=scores, top=tops,
                                    **{k: case[k] for k in ("greedy_token_ids",) if k in case}))
        if stream.read(1):
            raise ValueError("Trailing row")
    return checksum.hexdigest(), rebuilt


def preflight(*, metadata=None, producer=None, calibration=None, logits=None, scores=None,
              scores_sha256=None, metadata_sha256=None, greedy_logits=None, greedy_logits_sha256=None):
    checks = {}

    def check(key, action, *requires):
        if any(checks[k] != "ok" for k in requires):
            checks[key] = "blocked"
            return
        try:
            checks[key] = "ok" if action() else "mismatch"
        except BAD_INPUT:
            checks[key] = "invalid"

    def load(key, path, *, document=False, expected=None):
        if path is None:
            checks[key] = "missing"
            return {}
        try:
            if not path.is_file() or not path.stat().st_size:
                raise ValueError("Expected nonempty file")
            if document:
                with path.open("rb") as stream:
                    raw = stream.read(MAX_BYTES + 1)
                data = _object(raw)
                actual = hashlib.sha256(raw).hexdigest()
            else:
                actual = sha(path)
            checks[key] = "ok"
            if expected is not None:
                check(key + "_sha256", lambda: actual == expected)
            return data if document else actual
        except BAD_INPUT:
            checks[key] = "invalid"
            return {}

    meta = load("metadata", metadata, document=True, expected=metadata_sha256)
    result = load("scores", scores, document=True, expected=scores_sha256)
    checks.setdefault("scores_sha256", "missing" if scores_sha256 is None else "blocked")
    if metadata_sha256 is not None:
        checks.setdefault("metadata_sha256", "blocked")
    source = load("producer", producer)
    fixtures = load("calibration", calibration)
    cases = meta.get("cases", [])
    review = meta.get("review", {})
    check("recipe", lambda: canonical({k: meta[k] for k in ("schema_version", *oracle.recipe())})
          == canonical(dict(schema_version=1, **oracle.recipe())), "metadata")
    check("inputs", lambda: _inputs(cases), "metadata")
    check("head_eos_vocab", lambda: review["head"] == "fp32" and type(review["eos"]) is int
          and review["eos"] == EOS and type(review["vocab"]) is int and review["vocab"] == oracle.vocab_size(), "metadata")
    check("origin", lambda: oracle.validate_origin(meta) is None and _unmarked(meta)
          and all(_unmarked(c) for c in cases) and _unmarked(review), "metadata")
    check("producer_sha256", lambda: source == meta["source_sha256"] == review["producer_sha256"],
          "producer", "metadata")
    check("calibration_sha256", lambda: fixtures == review["calibration_sha256"], "calibration", "metadata")
    if (checks["inputs"] == "ok" and isinstance(review, dict)
            and (not review.get("greedy_sha256") or any("greedy_token_ids" not in c for c in cases))):
        checks["greedy_ids_sha256"] = "missing"
    else:
        check("greedy_ids_sha256", lambda: _greedy(cases, review), "inputs")
    check("review_declaration", lambda: review["calibrated"] is True and isinstance(review["reviewer"], str)
          and review["reviewer"].strip(), "metadata")
    check("score_structure", lambda: oracle.reviewed(result) and _unmarked(result)
          and all(_unmarked(c) for c in result["cases"]), "scores")

    for mode, path in (("teacher", logits), ("greedy", greedy_logits)):
        if path is None:
            checks[mode + "_rows"] = "missing"
            continue
        if checks["inputs"] != "ok" or (mode == "greedy" and checks["greedy_ids_sha256"] != "ok"):
            checks[mode + "_rows"] = "blocked"
            continue
        try:
            if not path.is_file():
                raise ValueError("Expected file")
            actual, rebuilt = _replay(path, cases, greedy=mode == "greedy")
        except BAD_INPUT:
            checks[mode + "_rows"] = "invalid"
            continue
        checks[mode + "_rows"] = "ok"
        if mode == "teacher":
            check("logits_sha256", lambda: actual == result["logits_sha256"] == meta.get("logits_sha256", actual),
                  "scores")
            check("reconstructed_scores", lambda: canonical(dict(meta, cases=rebuilt, logits_sha256=actual))
                  == canonical(result), "scores")
        elif greedy_logits_sha256 is not None:
            check("greedy_logits_sha256", lambda: actual == greedy_logits_sha256)
    checks.setdefault("logits_sha256", "blocked")
    checks.setdefault("reconstructed_scores", "blocked")
    checks.setdefault("greedy_logits_sha256", "missing" if greedy_logits_sha256 is None else "blocked")
    return dict(status="consistent_local_only" if set(checks.values()) == {"ok"} else "blocked",
                checks=checks, qualified=False, independence_verified=False,
                external_review=["producer and checkpoint provenance", "stage calibration and margins",
                                 "free-running greedy trace provenance", "reviewer authentication"])


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("producer", "calibration", "metadata", "logits", "scores", "greedy-logits"):
        cli.add_argument("--" + name, type=Path, help="Explicit local file")
    for name in ("scores", "greedy-logits", "metadata"):
        cli.add_argument("--" + name + "-sha256", help="Separately recorded digest")
    report = preflight(**vars(cli.parse_args(argv)))
    print(json.dumps(report, indent=2, sort_keys=True))
    return int(report["status"] == "blocked")


if __name__ == "__main__":
    raise SystemExit(main())
