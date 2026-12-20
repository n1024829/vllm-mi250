"""Protect the original controls while probing two alternative response policies."""

from copy import deepcopy

import pytest

from tests.helpers import mini_response as response
from vllm_cdna2.io import digest


def test_response_matrix(monkeypatch):
    tests = list(response.requests())
    original = response.fixtures()
    assert len(tests) == 14
    assert [k for k, arm, _ in tests if arm == "headroom"] == list(response.ANSWERS)
    assert {k for k, arm, _ in tests if arm == "answer-first"} == {k for k in original if k.endswith("/none")}
    for k, arm, body in tests:
        base = original[k]
        lock = response.LOCKS[k + "/original"]
        assert digest(base) == lock["request"]
        prompt = [11] * lock["count"]
        monkeypatch.setitem(lock, "prompt", digest(prompt))
        if arm == "answer-first":
            assert body["max_tokens"] == base["max_tokens"]
            assert body["messages"] == base["messages"] + [dict(role="assistant", content="")]
            assert not body["add_generation_prompt"] and body["continue_final_message"]
            prompt += [response.MODEL, response.TEXT]
        else:
            assert (
                body == dict(base, max_tokens=response.LIMITS[k]) and body["max_tokens"] > base["max_tokens"]
            )
        assert response.check_input(k, arm, body, prompt) == lock
        for change, ids in (
            ({"temperature": 1}, prompt),
            ({"max_tokens": 500}, prompt),
            ({}, prompt[:-1]),
            ({}, [7] + prompt[1:]),
        ):
            with pytest.raises(ValueError):
                response.check_input(k, arm, dict(body, **change), ids)
    assert original == response.fixtures()


def test_response_measurement():
    checks = [
        dict(
            case=k,
            arm=a,
            request_sha256=digest(body),
            max_tokens=body["max_tokens"],
            complete=True,
            passed=None if k == "tool/none" else True,
            token_match=True,
            raw_finish="stop",
            eos=True,
            malformed=False,
            generated=34,
            reasoning_count=0,
            raw_calls=0,
            parsed_calls=0,
            visible_chars=22,
        )
        for k, a, body in response.requests()
    ]
    report = dict(diagnostic=True, checks=checks)
    assert response.validate(report) == dict(count=14, failures=0, diagnostic=True)
    checks[-1]["passed"] = False
    assert response.validate(report)["failures"] == 1
    for change in (
        dict(raw_finish="length"),
        dict(eos=False),
        dict(generated=500),
        dict(raw_calls=1),
        dict(reasoning_count=1),
        dict(visible_chars=0),
        dict(malformed=True),
    ):
        bad = deepcopy(report)
        bad["checks"][-1].update(change)
        with pytest.raises(ValueError):
            response.validate(bad)
    with pytest.raises(ValueError):
        response.validate(dict(report, checks=checks[:-1]))
