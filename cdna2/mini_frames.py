"""Offline Mini response diagnostics. Never decode or export reasoning spans."""

from collections import Counter

from .io import digest

CONTRACT = "vllm-0.35.0-native"
# Pinned Mini tokenizer. Positions in summaries are zero-based generated offsets.
MODEL, TEXT, EOS, THINK, END, CALL = 200001, 200004, 200006, 200008, 200010, 200049


def expected_finish(mode, calls):
    if mode not in ("named", "required", "auto", "none") or calls not in (0, 1):
        raise ValueError("Unknown choice or parallel calls")
    if (mode in ("named", "required") and not calls) or (mode == "none" and calls):
        raise ValueError("Call count contradicts choice")
    return "tool_calls" if calls and mode != "named" else "stop"


def summary(payload):
    (choice,) = payload["choices"]
    ids = choice.get("token_ids") or []
    message = choice["message"]
    visible = len((message.get("content") or "").strip())
    state = "between"
    reasoning = 0
    malformed = False
    first_text = first_end = None
    for offset, token in enumerate(ids):
        if token == EOS:
            malformed |= state != "between" or offset != len(ids) - 1
            state = "ended"
        elif token == MODEL:
            malformed |= state != "between"
            state = "role"
        elif token in (THINK, TEXT, CALL):
            malformed |= state != "role"
            state = {THINK: "thinking", TEXT: "text", CALL: "call"}[token]
            if token == TEXT and first_text is None:
                first_text = offset
        elif token == END:
            if state == "thinking" and first_end is None:
                first_end = offset
            malformed |= state not in ("thinking", "text", "call")
            state = "between"
        elif state == "thinking":
            reasoning += 1
        elif state not in ("text", "call"):
            malformed = True
    # Count repeat occurrences, never the n-grams themselves.
    spans = Counter(tuple(ids[i : i + 8]) for i in range(len(ids) - 7))
    usage = payload.get("usage") or {}
    reported = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    return dict(
        generated=len(ids),
        generated_sha256=digest(ids),
        raw_finish=choice["finish_reason"],
        eos=bool(ids) and ids[-1] == EOS,
        state=state,
        malformed=malformed,
        thinking_blocks=ids.count(THINK),
        first_thinking_end=first_end,
        first_text=first_text,
        visible_chars=visible,
        reasoning_count=reasoning,
        reasoning_agrees=None if reported is None else reported == reasoning,
        raw_calls=ids.count(CALL),
        parsed_calls=len(message.get("tool_calls") or []),
        repeated_8grams=sum(n - 1 for n in spans.values()),
        max_8gram_count=max(spans.values(), default=0),
    )
