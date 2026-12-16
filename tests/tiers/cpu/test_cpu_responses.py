"""Synthetic offline comparisons. No model, tokenizer, tool dispatch or network."""

from copy import deepcopy
import json
from pathlib import Path

import pytest

from cdna2.io import digest, read, save
from cdna2.mini_frames import CALL, END, EOS, HELIUM_NAME, MODEL, TEXT, THINK, summary
from inkling_helpers import mini_probe as probe, mini_response as response
from scripts import cpu_responses as cpu
from scripts.mi210 import held_out


def raw(prompt, ids, reasoning, finish="stop", text="He", calls=0):
    message = dict(content=text, reasoning="private test payload", tool_calls=[{}] * calls)
    return dict(prompt_token_ids=prompt, choices=[dict(message=message, token_ids=ids, finish_reason=finish)],
                usage=dict(prompt_tokens=len(prompt), completion_tokens=len(ids),
                           completion_tokens_details=dict(reasoning_tokens=reasoning)))


def control(key, payload, complete):
    lock = probe.LOCKS[key + "/original"]
    body = probe.fixtures()[key]
    effort = body["reasoning_effort"]
    sampling = dict(max_tokens=lock["budget"], temperature=0, min_tokens=0, ignore_eos=False,
                    stop=[], stop_token_ids=[], eos_id=EOS, skip_special_tokens=False,
                    thinking_token_budget=None, seed=body.get("seed"), reasoning_effort=effort,
                    continued=False, enable_thinking=effort != "none", declaration=key == "tool/named")
    ids = payload["choices"][0]["token_ids"]
    return dict(case=key, arm="original", sampling=sampling, complete=complete, request_sha256=lock["request"],
                prompt_sha256=lock["prompt"], prompt_tokens=lock["count"],
                markers=[[i, probe.MARKERS[t]] for i, t in enumerate(ids) if t in probe.MARKERS],
                **summary(payload))


def short(monkeypatch, folder=None, *, early=False):
    """Use the real budget inspector, with synthetic prompts pinned only in memory."""
    checks, budgets, originals = [], [], {}
    for key in probe.CONTROLS:
        lock = probe.LOCKS[key + "/original"]
        prompt = [13] * lock["count"]
        monkeypatch.setitem(lock, "prompt", digest(prompt))
        if key == "tool/named":
            payload = raw(prompt, [MODEL, *HELIUM_NAME, CALL, 8, END, EOS], 0, text="", calls=1)
        elif key in probe.ANSWERS and not early:
            n = lock["budget"] - 2
            payload = raw(prompt, [MODEL, THINK] + [7]*n, n, "length", "")
        else:
            payload = raw(prompt, [MODEL, THINK, 7, END, MODEL, TEXT, 9, END, EOS], 1)
        originals[key] = payload
        checks.append(control(key, payload, early or key not in probe.ANSWERS))
        if folder:
            save(folder / "private" / (key.replace("/", "-") + "-original.json"), payload)

    for key, body in probe.budget_requests():
        cap = body["thinking_token_budget"]
        original = originals[key]
        ids = original["choices"][0]["token_ids"]
        limit = min(cap, 1) if early else cap
        blocks = 2 if key == "tool/none" and cap in (0, 16) else 1
        generated = (ids[:limit+2] + [END])*blocks + [MODEL, TEXT, 9, END, EOS]
        payload = raw(original["prompt_token_ids"], generated, blocks*limit)
        if folder:
            save(folder / "private" / (key.replace("/", "-") + f"-budget-{cap}.json"), payload)
        budgets.append(dict(probe.budget_row(key, body, payload, ids), complete=True, elapsed=0.2))
    return dict(diagnostic=True, scores=[], checks=checks, budgets=budgets)


def followup():
    checks = []
    for key, arm, body in response.requests():
        direct = arm == "answer-first"
        lock = probe.LOCKS[key + "/original"]
        expected = probe.LOCKS.get(key + "/" + arm, lock)
        n = 5 if direct else lock["budget"] + 6
        checks.append(dict(case=key, arm=arm, max_tokens=body["max_tokens"], request_sha256=digest(body),
                           prompt_tokens=lock["count"] + 2*direct, prompt_sha256=expected["prompt"],
                           generated=n, generated_sha256=digest([key, arm]), reasoning_count=0,
                           token_match=None if direct else True, complete=True, raw_finish="stop", eos=True,
                           malformed=False, raw_calls=0, parsed_calls=0, visible_chars=2,
                           passed=None if key == "tool/none" else True, symbol=True if key == "tool/none" else None))
    return dict(mode="eager", prefix_cache=False, diagnostic=True, checks=checks)


def held(direct):
    checks = []
    for key, body, limits, expected in held_out.cases(direct):
        for limit in limits:
            frame = summary(raw([], [MODEL, TEXT, 8, END, EOS], 0))
            checks.append(dict(case=key, max_tokens=limit, prompt_sha256=digest([key, direct]),
                               request_sha256=digest(dict(body, max_tokens=limit)), complete=True,
                               passed=True, token_match=True, **frame))
            if direct:
                checks[-1]["exact"] = True
    return dict(diagnostic=True, checks=checks, direct=direct, graph_replay_verified=True)


def test_matrix_and_fixture_identity():
    root = Path(__file__).resolve().parents[3]
    # Canonical JSON is independent of checkout line endings.
    assert digest(probe.LOCKS) == "84bc9d0c47e562f04d474383aeff42c1163eaf6eb6ef7255e2a3d55e5cfe33d6"
    assert digest(read(root / "cdna2/data/prompts.json")) == "208badd79dd170e87fef880ee9aee9bf1f306f57824b714236487f826405d69d"
    assert digest(read(root / "tests/tiers/model/api_requests.json")) == "7c974b0a0ee4efd219160a5e8ebd8897be5e8d296c40b56a9ebfa96df67a3e99"
    before = probe.fixtures()
    report = cpu.compare()
    assert report["originals"] == "unavailable"
    keys = {(r["case"], r["mode"], r["prefix_cache"], r["intervention"]) for r in report["rows"]}
    assert len(keys) == len(report["rows"]) == 5 + 9 + 4 + 4*14 + 36 + 18 + 6
    assert all(r["outcome"] == "unavailable" and "generated" not in r for r in report["rows"])
    assert before == probe.fixtures()
    assert [r["max_tokens"] for r in report["rows"][:5]] == [256, 128, 256, 256, 128]


def test_short_recomputed_and_redacted(tmp_path, monkeypatch):
    receipt = short(monkeypatch, tmp_path)
    receipt["checks"][0].update(secret="private test payload", token_ids=[123456], message={"text": "private"})
    receipt["budgets"][0]["debug"] = "private test payload"
    report = cpu.compare(reasoning=receipt, private=tmp_path)
    assert report["originals"] == "failed"
    rows = [r for r in report["rows"] if "thinking_token_budget" in r]
    assert [r["thinking_token_budget"] for r in rows] == [192, 224, 128, 64, 0, 64, 32, 16, 0]
    for row in rows:
        assert row["outcome"] == "complete" and row["within_allowance"] and row["token_match"]
        assert row["boundary"] == row["first_thinking_end"] == row["thinking_token_budget"] + 2
        assert row["ended_at_budget"] and row["final_end"] == row["final_eos"] - 1 == row["generated"] - 2
    assert rows[-2]["reopened"] and rows[-2]["reasoning_count"] == 32 and rows[-2]["longest_block"] == 16
    assert rows[-1]["reopened"] and rows[-1]["reasoning_count"] == 0 and rows[-1]["boundary"] == 2
    for text in (json.dumps(report), "\n".join(cpu.markdown(report))):
        assert all(s not in text for s in ("private", "123456", "token_ids", "sha256", str(tmp_path)))
    receipt["budgets"][0]["token_match"] = False
    with pytest.raises(ValueError, match="evidence changed"):
        cpu.compare(reasoning=receipt, private=tmp_path)


def test_only_originals_decide(monkeypatch):
    receipt = short(monkeypatch)
    extra = followup()
    extra["checks"][1]["symbol"] = False
    extra["checks"][2]["passed"] = False
    report = cpu.compare(reasoning=receipt, responses=[extra], held=held(False), direct=held(True))
    assert report["originals"] == "failed"
    rows = report["rows"]
    assert all(r["exhausted"] and r["outcome"] == "length" for r in rows[:2])
    assert rows[4]["raw_calls"] == rows[4]["parsed_calls"] == 1 and rows[4]["outcome"] == "complete"
    assert rows[4]["visible_chars"] == 0
    assert all(r["outcome"] == "complete" for r in rows if "thinking_token_budget" in r)
    headroom, tool, first = [r for r in rows if r["intervention"] in ("headroom", "answer-first")][:3]
    assert headroom["complete"] and headroom["prefix_tokens"] == 256 < headroom["generated"]
    assert headroom["prefix_basis"] == "historical-cutoff"
    assert tool["complete"] and tool["outcome"] == "no-call-symbol-absent"
    assert first["complete"] and first["outcome"] == "incorrect-content" and first["token_match"] is None
    assert cpu.compare(responses=[extra])["originals"] == "unavailable"
    with pytest.raises(ValueError):
        cpu.compare(responses=[extra, extra])
    extra["checks"][0]["prompt_sha256"] = digest("changed")
    with pytest.raises(ValueError, match="changed response"):
        cpu.compare(responses=[extra])


def test_exact_empty_loop_needs_the_full_output_hash(monkeypatch):
    data = short(monkeypatch, early=True)
    zeros = [r for r in data["budgets"] if r["thinking_token_budget"] == 0]
    for r in zeros:
        cap = r["max_tokens"]
        ids = ([MODEL, THINK, END] * 86)[:cap]
        r.update(summary(raw([], ids, 0, "length", "")), complete=False, reopened=True)
        if r["symbol"] is not None:
            r["symbol"] = False

    def results():
        return [r for r in cpu.compare(reasoning=data)["rows"] if r.get("thinking_token_budget") == 0]

    rows = results()
    assert [(r["thinking_blocks"], r["state"]) for r in rows] == [(85, "role"), (43, "thinking")]
    assert all(r["empty_thinking_loop"] and r["outcome"] == "length" for r in rows)
    zeros[0]["generated_sha256"] = digest("other")
    assert not results()[0]["empty_thinking_loop"]
    zeros[1]["visible_chars"] = 1
    with pytest.raises(ValueError, match="inconsistent empty thinking loop"):
        results()


def test_zero_comparison_accepts_earlier_text_and_rejects_drift(monkeypatch):
    control = short(monkeypatch, early=True)
    candidate = deepcopy(control)
    for row in candidate["budgets"]:
        if row["thinking_token_budget"] == 0:
            ids = [MODEL, TEXT, 9, END, EOS]
            row.update(summary(raw([], ids, 0)), token_match=False, ended_at_budget=False, reopened=False)
    assert cpu.compare_zero(control, candidate) == dict(
        diagnostic=True, count=14, matched_controls=5, matched_positive=7, zero_completed=2, symbol=True)
    graph = dict(mode="decode-graph", prefix_cache=False, graph_replay_verified=True,
                 full_graph_counts={"1": 7})
    assert cpu.compare_zero(dict(control, **graph), dict(candidate, **graph), mode="decode-graph") == (
        cpu.compare_zero(control, candidate))
    with pytest.raises(ValueError, match="wrong reasoning profile"):
        cpu.compare_zero(control, dict(candidate, **graph), mode="decode-graph")
    with pytest.raises(ValueError, match="wrong reasoning profile"):
        cpu.compare_zero(dict(control, **graph), dict(candidate, **graph))
    # Absence of the symbol is a separate content score, independent of no-call compliance.
    candidate["budgets"][-1]["symbol"] = False
    assert not cpu.compare_zero(control, candidate)["symbol"]
    for key, index, change in (
        ("checks", 0, dict(generated_sha256=digest("changed"))),
        ("budgets", 0, dict(generated_sha256=digest("changed"), token_match=False)),
        ("budgets", -1, dict(complete=False)),
        ("budgets", -1, dict(first_text=2)),
        ("budgets", -1, dict(visible_chars=0)),
        ("budgets", -1, dict(parsed_calls=1)),
        ("budgets", -1, dict(ended_at_budget=True)),
    ):
        bad = deepcopy(candidate)
        bad[key][index].update(change)
        with pytest.raises(ValueError):
            cpu.compare_zero(control, bad)
    with pytest.raises(ValueError):
        cpu.compare_zero(control, control)
    candidate["budgets"].pop()
    with pytest.raises(ValueError):
        cpu.compare_zero(control, candidate)


def test_reasoning_graph_replay_is_live_and_rechecked(tmp_path, monkeypatch, capsys):
    log = tmp_path / "logs/server.log"
    log.parent.mkdir()
    startup = b"| 1 | 1 | 0 | FULL | 900 |\n"
    partial = b"| 1 | 1 | 0 | PIECEWISE | 9 |\n| 1 | 1 | 0 | FULL | 1 |\n"
    log.write_bytes(startup + partial)
    with pytest.raises(ValueError, match="missing ordinary graph replay"):
        probe.graph_replays(tmp_path, len(startup))
    live = b"| 1 | 1 | 0 | FULL | 7 |\n"
    log.write_bytes(startup + live)
    counts = probe.graph_replays(tmp_path, len(startup))
    assert counts == {"1": 7}
    receipt = dict(short(monkeypatch, tmp_path), mode="decode-graph", prefix_cache=False,
                   graph_replay_verified=True, full_graph_counts=counts)
    save(tmp_path / "dispatch.json", dict(mode_requested="decode-graph", graph_replay_verified=True,
                                          full_graph_counts=counts))
    log.write_bytes(startup + live + startup)
    rows = cpu.compare(reasoning=receipt, private=tmp_path, reasoning_mode="decode-graph")["rows"]
    assert all(r["mode"] == "decode-graph" for r in rows[:14])
    save(tmp_path / "receipt.json", receipt)
    cli = ["cpu_responses", "--reasoning", str(tmp_path / "receipt.json"), "--verify-private"]
    monkeypatch.setattr("sys.argv", [*cli, "--reasoning-mode", "decode-graph"])
    cpu.main()
    assert json.loads(capsys.readouterr().out)["rows"] == rows
    monkeypatch.setattr("sys.argv", cli)
    with pytest.raises(SystemExit):
        cpu.main()
    with pytest.raises(ValueError, match="unexpected graph evidence"):
        probe.check_mode(dict(receipt, mode="eager"), "eager")
    for change in ({"full_graph_counts": {"1": 1}}, {"graph_replay_verified": False}, {"prefix_cache": True}):
        with pytest.raises(ValueError):
            probe.check_mode(dict(receipt, **change), "decode-graph", tmp_path)
    log.write_bytes(startup + live.replace(b"7", b"9"))
    with pytest.raises(ValueError, match="changed graph replay"):
        probe.check_mode(receipt, "decode-graph", tmp_path)


def test_early_natural_stop_and_changed_prefix(monkeypatch):
    data = short(monkeypatch, early=True)
    report = cpu.compare(reasoning=data)
    assert report["originals"] == "passed"
    first = next(r for r in report["rows"] if r["intervention"] == "thinking-192")
    assert first["boundary"] is first["ended_at_budget"] is None
    assert first["token_match"] and first["prefix_tokens"] == first["generated"] == 9
    assert not first["exhausted"]
    data = short(monkeypatch)
    data["budgets"][0]["token_match"] = False
    data["budgets"] = data["budgets"][:1]
    report = cpu.compare(reasoning=data)
    variants = [r for r in report["rows"] if "thinking_token_budget" in r]
    assert variants[0]["complete"] and variants[0]["prefix"] == "changed"
    assert all(r["outcome"] == "unavailable" and "ended_at_budget" not in r for r in variants[1:])
    assert [r["expected_boundary"] for r in variants] == [194, 226, 130, 66, 2, 66, 34, 18, 2]


@pytest.mark.parametrize("fault", ["missing-end", "no-thinking", "duplicate", "reordered", "changed-prompt",
                                   "changed-original", "wrong-boundary", "missing-eos", "bad-time", "early-length"])
def test_invalid_evidence(monkeypatch, fault):
    data = short(monkeypatch)
    checks, budgets = data["checks"], data["budgets"]
    if fault == "missing-end":
        del checks[2]["markers"][-2]
    elif fault == "no-thinking":
        checks[0]["markers"].pop()
    elif fault == "duplicate":
        budgets[1] = deepcopy(budgets[0])
    elif fault == "reordered":
        checks.reverse()
    elif fault == "changed-prompt":
        budgets[0]["prompt_sha256"] = digest("changed")
    elif fault == "changed-original":
        budgets[0]["original_sha256"] = digest("changed")
    elif fault == "wrong-boundary":
        budgets[0]["boundary"] += 1
    elif fault == "missing-eos":
        budgets[0]["eos"] = False
    elif fault == "bad-time":
        budgets[0]["elapsed"] = float("nan")
    elif fault == "early-length":
        budgets[0].update(raw_finish="length", complete=False)
    with pytest.raises(ValueError):
        cpu.compare(reasoning=data)


def test_no_call_vs_content_and_direct_wording():
    requests, direct = held(False), held(True)
    symbols = requests["checks"][18:]
    symbols[0]["passed"] = False
    symbols[0]["generated_sha256"] = digest("different")
    symbols[1]["token_match"] = False
    direct["checks"][0].update(passed=False, exact=False)
    direct["checks"][1]["exact"] = False
    report = cpu.compare(held=requests, direct=direct)
    rows = [r for r in report["rows"] if r["case"] == "symbol-0"]
    assert [r["outcome"] for r in rows] == ["no-call-symbol-absent", "complete", "complete",
                                            "incorrect-direct", "inexact-direct", "complete"]
    assert rows[0]["token_match"] is rows[3]["token_match"] is None
    assert rows[1]["token_match"] is False and rows[1]["prefix_tokens"] == rows[0]["generated"]
    assert rows[1]["prefix_basis"] == "previous-limit"
    symbols[0].update(raw_calls=1, complete=False)
    symbols[1].update(raw_calls=1, parsed_calls=1, complete=False, passed=False)
    symbols[2].update(visible_chars=0, complete=False, passed=False)
    report = cpu.compare(held=requests)
    assert [r["outcome"] for r in report["rows"] if r["case"] == "symbol-0"][:3] == [
        "call-mismatch", "unexpected-call", "no-visible-text"]
    requests["checks"].reverse()
    with pytest.raises(ValueError):
        cpu.compare(held=requests)


def test_redacted_history_and_cli(monkeypatch, tmp_path, capsys):
    save(tmp_path / "follow/audit.json", dict(responses={"answers-eager-0": followup()["checks"]}))
    save(tmp_path / "long/audit.json", dict(heldout=held(False)))
    save(tmp_path / "focus/audit.json", dict(symbols=held(True)))
    monkeypatch.setattr("sys.argv", ["cpu_responses", "--history", str(tmp_path)])
    cpu.main()
    report = json.loads(capsys.readouterr().out)
    assert report["originals"] == "unavailable"
    assert sum(r["outcome"] == "complete" for r in report["rows"]) == 14 + 36 + 18
    data = short(monkeypatch)
    data["budgets"][0]["elapsed"] = "secret payload"
    save(tmp_path / "receipt.json", data)
    monkeypatch.setattr("sys.argv", ["cpu_responses", "--reasoning", str(tmp_path / "receipt.json")])
    with pytest.raises(SystemExit):
        cpu.main()
    error = capsys.readouterr().err
    assert "invalid" in error and "secret" not in error and str(tmp_path) not in error


def test_shorter_than_boundary_and_reopened_exhaustion(monkeypatch):
    data = short(monkeypatch)
    first, last = data["budgets"][0], data["budgets"][-1]
    early = [MODEL, THINK, 7, END, MODEL, TEXT, 9, END, EOS]
    first.update(summary(raw([], early, 1)), token_match=False, ended_at_budget=False,
                 longest_block=1, reopened=False)
    # Every zero-allowance block closes immediately, yet reopening consumes the limit.
    ids = [MODEL, THINK, END]*42 + [MODEL, THINK]
    last.update(summary(raw([], ids, 0, "length", "")), complete=False, symbol=False)
    rows = [r for r in cpu.compare(reasoning=data)["rows"] if "thinking_token_budget" in r]
    assert rows[0]["outcome"] == "complete" and rows[0]["prefix"] == "short"
    assert not rows[0]["ended_at_budget"] and rows[0]["frame_closed"]
    assert rows[-1]["exhausted"] and not rows[-1]["frame_closed"] and rows[-1]["reopened"]
    assert rows[-1]["thinking_blocks"] == 43 and rows[-1]["within_allowance"]
    assert rows[-1]["ended_at_budget"] and rows[-1]["longest_block"] == 0
    first["token_match"] = True
    with pytest.raises(ValueError):
        cpu.compare(reasoning=data)


def test_history_binds_exact_json_to_the_same_output(monkeypatch, tmp_path):
    data = short(monkeypatch)
    data.pop("budgets")
    key = probe.ANSWERS[0]
    lock = probe.LOCKS[key + "/original"]
    ids = [MODEL, THINK] + [7]*227 + [END, MODEL, TEXT] + [8]*24
    data["checks"][0] = control(key, raw([], ids, 227, "length", "{}"), False)
    monkeypatch.setitem(probe.HISTORY, key, digest(ids))
    save(tmp_path / "reasoning.json", data)
    cutoff = dict(case="screening-5", request_sha256=lock["request"], prompt_sha256=lock["prompt"],
                  limit=256, finish_reason="length", tool_calls=False, completion_tokens=256, visible=2,
                  reasoning_tokens=227, ends_eos=False, generated_sha256=digest(ids))
    suite = {"eager-cache1": {"effort-none.jsonl": {
        "failed": [cutoff], "json_checks": {"screening-5": dict(exact_json=True)}}}}
    save(tmp_path / "cases-summary-4.json", suite)
    report = cpu.history(tmp_path)
    original = report["rows"][0]
    assert original["content_ok"] and original["outcome"] == "length" and not original["frame_closed"]
    assert original["content_source"] == "model-suite" and report["originals"] == "failed"
    cutoff["generated_sha256"] = digest("other")
    save(tmp_path / "cases-summary-4.json", suite)
    assert "content_ok" not in cpu.history(tmp_path)["rows"][0]
