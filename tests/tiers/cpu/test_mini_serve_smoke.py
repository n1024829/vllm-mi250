"""Exercise the live probe's HTTP, streaming and counter checks without a server."""
import io
import json
import threading
import urllib.error
import urllib.request

import pytest

from scripts.mini_serve_smoke import check


def counters(done, fault):
    values = {
        "num_requests_running": 0, "num_requests_waiting": 0,
        "num_preemptions_total": int(fault == "preemption"),
        "spec_decode_num_drafts_total": 40, "spec_decode_num_draft_tokens_total": 280,
        "spec_decode_num_verified_tokens_total": 280,
        "spec_decode_num_accepted_tokens_total": 0 if fault == "no acceptance" else 70,
    }
    for phase in ("prefill", "decode"):
        values[f"request_{phase}_time_seconds_count"] = 4
        values[f"request_{phase}_time_seconds_sum"] = 1
    lines = [f'vllm:{key}{{model="mini"}} {value * done}' for key, value in values.items()]
    for pos in range(7):
        lines.append(f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{position="{pos}"}} {10 * done}')
        if pos != 6 or fault != "short block":
            lines.append(f'vllm:spec_decode_num_verified_tokens_per_pos_total{{position="{pos}"}} {40 * done}')
    return io.BytesIO("\n".join(lines).encode())


def event(**data):
    return b"data: " + json.dumps(data).encode() + b"\n\n"


@pytest.mark.parametrize(("fault", "expected"), [
    ("", None), ("allows greedy", "Missing probabilistic"), ("bad usage", "token accounting"),
    ("no acceptance", "acceptance by position"), ("preemption", "Preemption"),
    ("short block", "verification across the seven proposals"),
])
def test_serve_probe(monkeypatch, fault, expected):
    overlap = threading.Barrier(4, timeout=5)
    reads = iter([False, False, True])
    cancelled = io.BytesIO(event(choices=[dict(index=0, token_ids=[2])]))

    class Stream(io.BytesIO):
        def __iter__(self):
            yield self.readline()
            overlap.wait()
            yield from self.readlines()

    def request(req, timeout):
        assert req.host == "127.0.0.1:8081"
        if req.selector == "/v1/models":
            return io.BytesIO(b'{"data":[{"id":"mini"}]}')
        if req.selector == "/metrics":
            assert cancelled.closed
            return counters(next(reads), fault)
        if req.selector == "/health":
            response = io.BytesIO()
            response.status = 200
            return response
        body = json.loads(req.data)
        assert body["model"] == "mini"
        if req.selector == "/v1/chat/completions":
            return io.BytesIO(b'{"choices":[{"finish_reason":"stop","message":{"content":"84"}}],'
                              b'"usage":{"completion_tokens":2}}')
        assert req.selector == "/v1/completions"
        if body.get("temperature") == 0:
            if fault == "allows greedy":
                return io.BytesIO()
            raise urllib.error.HTTPError(req.full_url, 400, "", {},
                                         io.BytesIO(b"Mini probabilistic DSpark requires temperature=1.0"))
        cap = body["max_tokens"]
        if cap == 512:
            return cancelled
        return Stream(event(choices=[dict(index=0, prompt_token_ids=body["prompt"], token_ids=[7])])
                      + event(choices=[dict(index=0, token_ids=[3]*(cap-1), finish_reason="length")])
                      + event(usage=dict(prompt_tokens=32, completion_tokens=cap + (fault == "bad usage")))
                      + b"data: [DONE]\n")

    monkeypatch.setattr(urllib.request, "urlopen", request)
    if expected:
        with pytest.raises(ValueError, match=expected):
            check(8081)
    else:
        result = check(8081)
        assert result["accepted"] == 70 and result["verified"] == 280
