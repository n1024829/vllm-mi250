import json
import time

from tests.helpers.dspark_pair import require
from vllm_cdna2 import serve


def parse(response, start, *, report_cache=False, record_events=False):
    prompt = finish = usage = None
    events, ids = [], []
    for line in response:
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            break
        chunk = json.loads(payload)
        require(not chunk.get("error"), "Stream error")
        for choice in chunk.get("choices", []):
            require(choice["index"] == 0 and finish is None and usage is None, "Unexpected stream choice")
            if choice.get("prompt_token_ids") is not None:
                require(prompt is None, "Repeated prompt")
                prompt = choice["prompt_token_ids"]
            if part := choice.get("token_ids"):
                events.append((time.perf_counter(), len(part)))
                ids.extend(part)
            finish = choice.get("finish_reason")
        if chunk.get("usage"):
            require(usage is None and finish, "Premature or repeated usage")
            usage = chunk["usage"]
    else:
        raise ValueError("Missing stream terminator")
    require(usage and prompt and events, "Missing usage or prompt")
    extra = {}
    if record_events:
        extra["timeline"] = events
    if report_cache:
        hits = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        require(type(hits) is int and 0 <= hits < len(prompt), "Missing prefix-cache accounting")
        extra["cached_tokens"] = hits
    return dict(
        **extra,
        prompt_token_ids=prompt,
        output_token_ids=ids,
        start=start,
        first=events[0][0],
        last=events[-1][0],
        end=time.perf_counter(),
        events=len(events),
        first_event_tokens=events[0][1],
        done=True,
        finish=finish,
        prompt_tokens=usage["prompt_tokens"],
        completion_tokens=usage["completion_tokens"],
    )


def request(tokens, cap):
    return dict(
        model=serve.MODEL,
        prompt=tokens,
        max_tokens=cap,
        temperature=0,
        seed=7,
        ignore_eos=False,
        skip_special_tokens=False,
        add_special_tokens=False,
        return_token_ids=True,
    )
