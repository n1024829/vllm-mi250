"""Replay paired redacted receipts with synthetic outcomes and no server."""

from copy import deepcopy
import json

import pytest

from cdna2.io import digest, save
from scripts import cpu_response_quality as quality
from scripts.mi210 import held_out


def receipt(direct=False):
    checks = []
    for name, body, caps, _ in held_out.cases(direct):
        disabled = name.startswith("symbol") and not direct
        for cap in caps:
            # Only the short disabled replies differ. Exactly one case contains the symbol.
            short = disabled and cap == 128
            checks.append(dict(case=name, max_tokens=cap, prompt_sha256=digest([direct, name]),
                               prompt_tokens=40, request_sha256=digest(dict(body, max_tokens=cap)),
                               generated=20 if short else 30, generated_sha256=digest([direct, name, short]),
                               token_match=not (disabled and cap == 192), state="ended", complete=True,
                               raw_finish="stop", raw_calls=0, parsed_calls=0, eos=True, malformed=False,
                               reasoning_count=5, reasoning_agrees=True, visible_chars=2,
                               passed=not disabled or name == "symbol-2", **({"exact": True} if direct else {})))
    return dict(checks=checks, diagnostic=True, direct=direct, build_sha256=digest("site"),
                graph_replay_verified=True, full_graph_counts={"1": 7})


def test_contract_content_and_change_by_limit(tmp_path, capsys):
    held, direct = receipt(), receipt(True)
    old = deepcopy(held)
    old["build_sha256"] = digest("earlier")
    old["checks"][18].update(complete=False, visible_chars=0, generated=128, raw_finish="length",
                             eos=False, state="thinking", generated_sha256=digest("old"))
    held["checks"][0]["message"] = "private text"
    save(tmp_path / "held", held)
    save(tmp_path / "direct", direct)
    save(tmp_path / "long/audit.json", dict(heldout=old))
    save(tmp_path / "focus/audit.json", dict(symbols=dict(direct, build_sha256=old["build_sha256"])))
    quality.main(["--held-out", str(tmp_path / "held"), "--direct", str(tmp_path / "direct"),
                  "--history", str(tmp_path)])
    out = capsys.readouterr().out
    assert "private" not in out and "sha256" not in out and "symbol-2" not in out
    report = json.loads(out)
    assert not report["semantic_reviewed"] and not report["same_build_as_prior"]
    groups = report["groups"]
    assert groups["json"]["correct_json"] == groups["direct"]["exact_symbol"] == 18
    disabled = groups["disabled"]
    assert disabled["zero_calls"] == disabled["complete"] == 18 and disabled["symbol_present"] == 3
    assert disabled["distinct_questions"] == 6 and disabled["questions_passing_all_limits"] == 1
    short, medium, long = disabled["by_limit"]
    assert short["prior"]["complete"] == short["matched_prior_outputs"] == 5
    assert short["prior"]["unscored"] == 1 and short["prior"]["zero_calls"] == 6
    assert medium["changed_outputs"] == 6 and long["changed_outputs"] == 0
    assert medium["changed_grade_when_both_complete"] == 0


def test_presence_is_not_exact_and_no_call_is_not_completion():
    held, direct = receipt(), receipt(True)
    for row in direct["checks"][:3]:
        row["exact"] = False
    held["checks"][18].update(complete=False, raw_calls=1, parsed_calls=1, raw_finish="tool_calls")
    groups = quality.compare(held, direct)["groups"]
    assert groups["direct"]["exact_symbol"] == 15
    assert groups["disabled"]["zero_calls"] == 17
    assert groups["disabled"]["unscored"] == 1


@pytest.mark.parametrize("change", ["wrong_build", "no_full", "false_pass", "repeat", "prior_drift",
                                    "changed_request", "same_output_new_grade", "same_prompt", "bad_count"])
def test_refuse_contradictory_pairs(change):
    held, direct = receipt(), receipt(True)
    old = deepcopy(held)
    if change == "wrong_build":
        direct["build_sha256"] = digest("other")
    elif change == "no_full":
        direct["full_graph_counts"]["1"] = 1
    elif change == "false_pass":
        held["checks"][0]["parsed_calls"] = 1
    elif change == "repeat":
        direct["checks"].append(direct["checks"][-1])
    elif change == "prior_drift":
        for row in old["checks"][:3]:
            row["prompt_sha256"] = digest("changed")
    elif change == "changed_request":
        held["checks"][0]["request_sha256"] = digest("other")
    elif change == "same_output_new_grade":
        held["checks"][19]["passed"] = True
    elif change == "same_prompt":
        for row in direct["checks"][:3]:
            row["prompt_sha256"] = held["checks"][18]["prompt_sha256"]
    elif change == "bad_count":
        held["checks"][0]["prompt_tokens"] = True
    with pytest.raises(ValueError):
        quality.compare(held, direct, prior=(old, direct))
