import pytest

from vllm_cdna2 import recall, serve
from vllm_cdna2.io import rows


def test_recall_diagnostics_never_replace_failure(tmp_path, monkeypatch):
    calls = []

    def chat(path, data, timeout):
        assert path == "/v1/chat/completions"
        calls.append(data)
        assert timeout > data["max_tokens"] / 4
        failed = len(calls) == 1
        count = 256 if failed else 310 if len(calls) == 2 else 7
        return {
            "choices": [
                {
                    "message": {"reasoning": "private text", "content": None if failed else "V9J2"},
                    "finish_reason": "length" if failed else "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 1710,
                "completion_tokens": count,
                "completion_tokens_details": {"reasoning_tokens": count - 2},
            },
        }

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
    first = dict(
        case="screening-6",
        reasoning_effort="low",
        finish_reason="length",
        prompt_tokens=1710,
        max_tokens=256,
        expected={"exact": "V9J2"},
        verdict="failed",
    )

    def retry(only, max_tokens, effort):
        assert (only, max_tokens, effort) == (6, 2386, "low")
        return [dict(first, max_tokens=max_tokens, finish_reason="stop", verdict="pass")]

    monkeypatch.setattr(serve, "application", retry)
    result = recall.context_limit(first, 4096)
    assert result["diagnostic"] and result["verdict"] == "pass" and first["verdict"] == "failed"
    with pytest.raises(ValueError, match="remaining context"):
        recall.context_limit(first, 1966)


def test_unterminated_thinking_and_repetition_are_redacted():
    from vllm_cdna2.models.inkling2_mini.mini_frames import END, EOS, MODEL, TEXT, THINK, summary

    ids = [MODEL, THINK] + [197] * 126
    message = dict(reasoning="private canary")
    choice = dict(token_ids=ids, message=message, finish_reason="length")
    report = summary(dict(choices=[choice]))
    assert report["state"] == "thinking" and not report["eos"] and not report["visible_chars"]
    assert report["first_text"] is report["first_thinking_end"] is None
    assert report["max_8gram_count"] == 119 and report["reasoning_count"] == 126
    assert "canary" not in str(report) and "197," not in str(report)
    ids.extend([END, MODEL, TEXT, 12, END, EOS])
    choice.update(finish_reason="stop")
    message.update(content="X")
    report = summary(dict(choices=[choice]))
    assert report["first_thinking_end"] == 128 and report["first_text"] == 130
    assert report["eos"] and report["visible_chars"] == 1 and not report["malformed"]


def test_original_suite_word_boundaries_and_markers(monkeypatch):
    import json

    from vllm_cdna2.io import read

    cases = read(serve.DATA / "prompts.json")
    answers = iter(
        [
            c.get("exact") or c.get("contains") or json.dumps(c["json"])
            for group in ("screening", "confirmation")
            for c in cases[group]
        ]
    )

    def call(*args, **kwargs):
        return dict(
            usage=dict(
                prompt_tokens=1710, completion_tokens=4, completion_tokens_details=dict(reasoning_tokens=2)
            ),
            choices=[dict(message=dict(content=next(answers)), finish_reason="stop")],
        )

    monkeypatch.setattr(serve, "call", call)
    suite = serve.application() + serve.application("confirmation")
    suite[6]["prompt_sha256"] = recall.ORIGINAL
    assert suite[6]["request_sha256"] == "dced6d5905f26e1d65b061568226ef87a623a2eb1a7758ac64d5aad1c2d32589"
    assert recall.check_suite(suite)
    for text in ("Hello", "He <|analysis|>", "He <|reasoning|>"):
        with pytest.raises(ValueError):
            recall.check_suite([dict(suite[0], observed=text), *suite[1:]])
