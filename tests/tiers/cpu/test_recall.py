import pytest

from cdna2 import recall, serve
from cdna2.io import rows


def test_recall_diagnostics_never_replace_failure(tmp_path, monkeypatch):
    calls = []

    def chat(path, data, timeout):
        assert path == "/v1/chat/completions"
        calls.append(data)
        assert timeout > data["max_tokens"] / 4
        failed = len(calls) == 1
        count = 256 if failed else 310 if len(calls) == 2 else 7
        return {"choices": [{"message": {"reasoning": "private text", "content": None if failed else "V9J2"},
                             "finish_reason": "length" if failed else "stop"}],
                "usage": {"prompt_tokens": 1710, "completion_tokens": count,
                          "completion_tokens_details": {"reasoning_tokens": count - 2}}}

    monkeypatch.setattr(serve, "call", chat)
    result = recall.probe(tmp_path)
    assert result["original"] == "failed" and result["verdict"] == "diagnostic"
    assert result["more_than_256_required"]
    first, extended, effort = calls
    assert extended == dict(first, max_tokens=1024)
    assert effort == dict(first, reasoning_effort="none")
    data = rows(tmp_path / "accuracy.jsonl")
    assert data[0]["reasoning_tokens"] == 254 and data[0]["observed"] == ""
    assert "private text" not in str(data)


def test_recall_does_not_retry_wrong_answer_with_more_tokens(tmp_path, monkeypatch):
    def chat(path, data, timeout):
        assert data["max_tokens"] == 256
        return {"choices": [{"message": {"content": "wrong"}, "finish_reason": "stop"}]}

    monkeypatch.setattr(serve, "call", chat)
    result = recall.probe(tmp_path)
    assert "extended" not in result and result["original"] == "failed"
    assert rows(tmp_path / "accuracy.jsonl")[0]["reasoning_tokens"] is None


def test_context_probe_is_bounded_and_leaves_failure_intact(monkeypatch):
    first = dict(case="screening-6", reasoning_effort="low", finish_reason="length", prompt_tokens=1710,
                 max_tokens=256, expected={"exact": "V9J2"}, verdict="failed")

    def retry(only, max_tokens, effort):
        assert (only, max_tokens, effort) == (6, 2386, "low")
        return [dict(first, max_tokens=max_tokens, finish_reason="stop", verdict="pass")]

    monkeypatch.setattr(serve, "application", retry)
    result = recall.context_limit(first, 4096)
    assert result["diagnostic"] and result["verdict"] == "pass" and first["verdict"] == "failed"
    with pytest.raises(ValueError, match="remaining context"):
        recall.context_limit(first, 1966)
