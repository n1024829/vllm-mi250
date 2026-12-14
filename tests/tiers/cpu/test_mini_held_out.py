"""Ensure held-out requests preserve mode and differ only in response budget."""
import json

import pytest

from cdna2.io import digest, read
from inkling_helpers.mini_cases import fixtures
from scripts.mi210 import held_out


@pytest.mark.parametrize("count", [1, 2, 6222])
def test_worker_and_held_out_use_same_post_start_graph_counts(tmp_path, count):
    (tmp_path / "logs").mkdir()
    boot = b"| 1 | 1 | 0 | FULL | 999 |\n"
    rows = f"| 1 | 1 | 0 | FULL | {count} |\n| 1 | 1 | 0 | NONE | 50 |\n"
    (tmp_path / "logs/server.log").write_bytes(boot + rows.encode())
    held_out.record_replay(tmp_path, {"graph_replay_verified": False, "method": "none"},
                           {"diagnostic": True}, len(boot))
    replay = dict(graph_replay_verified=count >= 2, full_graph_counts={"1": count})
    assert read(tmp_path / "dispatch.json") == dict(method="none", **replay)
    assert read(tmp_path / "receipt.json") == dict(diagnostic=True, **replay)


def test_held_out_limits():
    original = fixtures()
    seen, rows = set(), []
    for key, body, caps, answer in held_out.cases():
        assert body["max_tokens"] == caps[0] < caps[1] < caps[2] == 512
        assert body not in original.values() and digest(body) not in seen
        seen.add(digest(body))
        if isinstance(answer, str):
            assert body["tool_choice"] == "none" and body["reasoning_effort"] == "low"
            assert held_out.correct(answer + ".", answer) and not held_out.correct(answer + "n", answer)
        else:
            assert body["reasoning_effort"] == "none" and "tools" not in body
            assert held_out.correct(json.dumps(answer), answer)
            assert not held_out.correct("{}", answer)
        for cap in caps:
            rows.append(dict(case=key, max_tokens=cap, prompt_sha256=digest(key),
                             request_sha256=digest(dict(body, max_tokens=cap)), generated=42,
                             complete=True, passed=True, token_match=True, eos=True, raw_finish="stop",
                             malformed=False, visible_chars=5, reasoning_agrees=True,
                             raw_calls=0, parsed_calls=0))
    assert len(seen) == 12 and original == fixtures()
    report = dict(checks=rows, graph_replay_verified=True)
    assert held_out.validate(report) == dict(diagnostic=True, count=36, failures=0, differing=0)
    for change in (dict(raw_calls=1), dict(raw_finish="length"), dict(prompt_sha256="changed"),
                   dict(request_sha256="changed"), dict(complete=False), dict(generated=0)):
        with pytest.raises(ValueError):
            held_out.validate(dict(report, checks=[*rows[:-1], dict(rows[-1], **change)]))


def test_direct_symbols_change_only_question():
    original = list(held_out.cases())[6:]
    direct = list(held_out.cases(direct=True))
    assert len(original) == len(direct) == 6
    checks = []
    for (key, req, caps, answer), (old_key, old, old_caps, old_answer) in zip(direct, original, strict=True):
        assert (key, caps, answer) == (old_key, old_caps, old_answer)
        assert req == dict(old, messages=req["messages"]) and req["tool_choice"] == "none"
        assert req["messages"] != old["messages"] and "just the symbol" in req["messages"][0]["content"]
        for cap in caps:
            checks.append(dict(case=key, max_tokens=cap, prompt_sha256=digest(key),
                               request_sha256=digest(dict(req, max_tokens=cap)), generated=32,
                               complete=True, exact=True, passed=True, token_match=True, eos=True,
                               raw_finish="stop", malformed=False, visible_chars=len(answer),
                               reasoning_agrees=True, raw_calls=0, parsed_calls=0))
    report = dict(checks=checks, direct=True, graph_replay_verified=True)
    assert held_out.validate(report)["count"] == 18
    with pytest.raises(ValueError):
        held_out.validate(dict(report, direct=False))
    checks[0]["passed"] = False
    with pytest.raises(ValueError):
        held_out.validate(report)
