"""The 4K budget diagnostic cannot authorize DSpark or alter the original requests."""
from copy import deepcopy
import json

import pytest

from cdna2 import mini_chat, serve
from cdna2.io import digest, save, sha
from cdna2.mini_frames import END, EOS, MODEL, TEXT, THINK
from inkling_helpers import mini_probe as probe
from scripts import dspark_device


def test_separate_chat_profile():
    trial, limits = mini_chat.profile()
    cmd = serve.serve_command(trial, **limits)
    def value(flag):
        return cmd[cmd.index(flag) + 1]
    assert value("--max-model-len") == str(262144 + 8192)
    assert json.loads(value("--override-generation-config")) == {"max_new_tokens": 8192}
    assert json.loads(value("--default-chat-template-kwargs")) == {"reasoning_effort": "high"}
    assert value("--max-num-seqs") == "1" and value("--max-num-batched-tokens") == "2048"
    assert value("--prefix-cache-retention-interval") == "16384" and "--enable-prefix-caching" in cmd
    assert value("--kv-cache-dtype") == "bfloat16" and "--enable-chunked-prefill" in cmd
    assert "--speculative-config" not in cmd
    assert serve.MINI_256K == 262912
    ordinary = serve.serve_command(dict(runtime="plugin", tp=1, prefix_cache=False, api_validation=True))
    assert "4096" in ordinary and "--override-generation-config" not in ordinary
    assert "--default-chat-template-kwargs" not in ordinary
    for change in (dict(max_seqs=2), dict(prefix_cache=False), dict(chunk_budget=512), dict(tp=2)):
        with pytest.raises(ValueError):
            serve.serve_command(dict(trial, **change), **limits)
    with pytest.raises(ValueError):
        mini_chat.profile(retention=0)


def response(prompt, ids, thinking, *, finish="stop"):
    return dict(prompt_token_ids=prompt, choices=[dict(token_ids=ids, finish_reason=finish,
                 message=dict(content="He"))], usage=dict(prompt_tokens=len(prompt),
                 completion_tokens=len(ids), completion_tokens_details=dict(reasoning_tokens=thinking)))


def test_short_measurements_rederived(tmp_path, monkeypatch):
    requests = list(probe.budget_requests())
    cases = probe.fixtures()
    assert len(requests) == 9
    data = dict(diagnostic=True, budgets=[], checks=[])
    for key, body in requests:
        cap = body["thinking_token_budget"]
        assert body == dict(cases[key], thinking_token_budget=cap)
        assert body["max_tokens"] == (128 if key == "tool/none" else 256)
        lock = probe.LOCKS[key + "/original"]
        prompt = [13] * lock["count"]
        monkeypatch.setitem(lock, "prompt", digest(prompt))
        original = [MODEL, THINK] + [7] * (body["max_tokens"] - 2)
        ids = original[:cap + 2] + [END, MODEL, TEXT, 33, END, EOS]
        raw = response(prompt, ids, cap)
        prefix = tmp_path / "private" / key.replace("/", "-")
        save(str(prefix) + "-original.json", response(prompt, original, len(original)-2, finish="length"))
        save(str(prefix) + f"-budget-{cap}.json", raw)
        row = probe.budget_row(key, body, raw, original)
        assert row["boundary"] == cap + 2 and row["token_match"] and row["ended_at_budget"]
        assert row["longest_block"] == cap and not row["reopened"] and row["reasoning_agrees"]
        assert "He" not in str(row) and "token_ids" not in row
        data["budgets"].append(dict(row, elapsed=1., complete=False))
        with pytest.raises(ValueError):
            probe.budget_row(key, dict(body, max_tokens=512), raw, original)
        with pytest.raises(ValueError):
            probe.budget_row(key, body, dict(raw, prompt_token_ids=[3]), original)
    probe.verify_budgets(tmp_path, data)
    with pytest.raises(ValueError, match="missing or reordered"):
        probe.verify(data, [], False)
    for change in (dict(max_tokens=320), dict(ended_at_budget=False), dict(elapsed=-1),
                   dict(complete=True, raw_finish="length"), dict(prompt_sha256="other")):
        bad = deepcopy(data)
        bad["budgets"][0].update(change)
        with pytest.raises(ValueError):
            probe.verify_budgets(tmp_path, bad)
    with pytest.raises(ValueError):
        probe.verify_budgets(tmp_path, dict(data, budgets=data["budgets"][:-1]))


def test_reopened_thinking_and_changed_prefix(monkeypatch):
    key = "tool/none"
    body = dict(probe.fixtures()[key], thinking_token_budget=16)
    lock = probe.LOCKS[key + "/original"]
    prompt = [17] * lock["count"]
    monkeypatch.setitem(lock, "prompt", digest(prompt))
    original = [MODEL, THINK] + [5] * 126
    ids = (original[:18] + [END]) * 2 + [MODEL, TEXT, 22, END, EOS]
    row = probe.budget_row(key, body, response(prompt, ids, 32), original)
    assert row["longest_block"] == 16 and row["reasoning_count"] == 32 and row["reopened"]
    assert row["token_match"] and row["ended_at_budget"] and row["symbol"]
    ids[4] += 1
    assert not probe.budget_row(key, body, response(prompt, ids, 32), original)["token_match"]
    unchanged = response(prompt, original, 126, finish="length")
    assert not probe.budget_row(key, body, unchanged, original)["ended_at_budget"]


def original_checks():
    rows = []
    for key in probe.CONTROLS:
        lock = probe.LOCKS[key + "/original"]
        body = probe.fixtures()[key]
        effort = body["reasoning_effort"]
        sampling = dict(max_tokens=lock["budget"], temperature=0, min_tokens=0,
                        ignore_eos=False, stop=[], stop_token_ids=[], eos_id=EOS,
                        skip_special_tokens=False, thinking_token_budget=None, seed=body.get("seed"),
                        reasoning_effort=effort, continued=False, enable_thinking=effort != "none",
                        declaration=key == "tool/named")
        count = int(key == "tool/named")
        rows.append(dict(case=key, arm="original", sampling=sampling, complete=True,
                         request_sha256=lock["request"], prompt_sha256=lock["prompt"],
                         prompt_tokens=lock["count"], generated=10, raw_finish="stop", eos=True,
                         malformed=False, markers=[[8, "end"], [9, "eos"]], visible_chars=3,
                         state="ended", reasoning_agrees=True, raw_calls=count, parsed_calls=count))
    return rows


def test_shorter_answers_do_not_release_dspark():
    data = dict(diagnostic=True, checks=original_checks(), budgets=[dict(complete=True)] * 9)
    assert probe.verify(data, [], False)["count"] == 5
    for i in (0, 1):
        bad = deepcopy(data)
        bad["checks"][i].update(complete=False, raw_finish="length", eos=False)
        with pytest.raises(ValueError, match="original controls failed"):
            probe.verify(bad, [], False)
        bad = deepcopy(data)
        bad["checks"][i]["sampling"]["thinking_token_budget"] = 64
        with pytest.raises(ValueError, match="settings"):
            probe.verify(bad, [], False)


def test_dspark_rechecks_short_queue(tmp_path, monkeypatch):
    folder = tmp_path / probe.DIRECTORY
    receipt = folder / "receipt.json"
    budgets = []
    ids = [MODEL, THINK, 7, 7, END, MODEL, TEXT, 33, END, EOS]
    for key, body in probe.budget_requests():
        lock = probe.LOCKS[key + "/original"]
        prompt = [13] * lock["count"]
        monkeypatch.setitem(lock, "prompt", digest(prompt))
        raw = response(prompt, ids, 2)
        prefix = folder / "private" / key.replace("/", "-")
        save(str(prefix) + "-original.json", raw)
        save(str(prefix) + f"-budget-{body['thinking_token_budget']}.json", raw)
        budgets.append(dict(probe.budget_row(key, body, raw, ids), elapsed=1., complete=False))
    data = dict(diagnostic=True, checks=original_checks(), scores=[], budgets=budgets)
    save(receipt, data)
    detail = dict(count=5, diagnostic=True, calls_sha256=sha(receipt))
    assert dspark_device.verify_reasoning(tmp_path, detail) == digest(data)
    with pytest.raises(ValueError, match="evidence changed"):
        dspark_device.verify_reasoning(tmp_path, dict(detail, calls_sha256="stale"))
    for change in (dict(budgets=budgets[:-1]), dict(scores=[{}]), dict(checks=data["checks"][:-1])):
        save(receipt, dict(data, **change))
        with pytest.raises(ValueError):
            dspark_device.verify_reasoning(tmp_path, dict(detail, calls_sha256=sha(receipt)))
    # A missing budget series cannot turn a five-control run into a full diagnostic.
    del data["budgets"]
    save(receipt, data)
    with pytest.raises(ValueError, match="missing or reordered"):
        dspark_device.verify_reasoning(tmp_path, dict(detail, calls_sha256=sha(receipt)))
