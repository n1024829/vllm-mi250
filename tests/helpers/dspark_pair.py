import math

from vllm_cdna2.io import save
from vllm_cdna2.models.inkling2_mini import draft_evidence
from vllm_cdna2.models.inkling2_mini.mini_frames import CALL, END, EOS, HELIUM_NAME, MODEL, summary


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def frame(item, ids, finish):
    """Strict native no-argument tool wrapper. Keep cap exits distinct from native completion."""
    require(finish in ("stop", "length") and item["eos"] == EOS and EOS not in ids[:-1], "Stop policy")
    if finish == "stop":
        require(ids[-2:] == [END, EOS], "Incomplete native stop")
    else:
        require(len(ids) == item["max_tokens"] and ids[-1] != EOS, "Unexpected length stop")
    normalized = list(ids)
    if CALL in ids:
        require(item["tool"] and ids.count(CALL) == 1, "Undeclared or repeated tool")
        i = ids.index(CALL)
        name = item["tool_ids"]
        require(i > len(name) and ids[i - len(name) - 1 : i] == [MODEL, *name], "Tool header")
        payload = [*item["payload_ids"], END]
        observed = ids[i + 1 : i + 1 + len(payload)]
        require(
            observed == payload or (finish == "length" and observed == payload[: len(observed)]),
            "Tool payload",
        )
        # Reuse the fixed-name frame checker only after verifying the actual name.
        normalized[i - len(name) : i] = HELIUM_NAME
    detail = summary(dict(choices=[dict(message={}, token_ids=normalized, finish_reason=finish)]))
    require(not detail["malformed"] and (finish != "stop" or detail["state"] == "ended"), "Native frame")
    return dict(
        finish=finish, calls=detail["raw_calls"], state=detail["state"], reasoning=detail["reasoning_count"]
    )


def stream(item, row):
    ids = row["output_token_ids"]
    require(
        row["prompt_token_ids"] == item["input_ids"]
        and row["done"] is True
        and row["prompt_tokens"] == len(item["input_ids"])
        and row["completion_tokens"] == len(ids)
        and 1 < len(ids) <= item["max_tokens"]
        and all(type(i) is int and 0 <= i < 200058 for i in ids)
        and row["first_event_tokens"] == 1
        and 2 <= row["events"] <= len(ids)
        and 0 <= row["start"] < row["first"] < row["last"] <= row["end"] < math.inf,
        "Incomplete or changed stream",
    )
    return frame(item, ids, row["finish"])


def marker(start, phase):
    return dict(start_id=start, phase=phase, observe_requested_steps=True)


def mark(out, start, phase):
    save(out / "draft-phase.json", marker(start, phase))


def kind_of(call, mode, *, depth=7, next_depth=None):
    """Only the separate diagnostic records K. Never infer K from a missing callback."""
    require(
        call.get("observe_requested_steps") is True and type(call.get("requested_steps")) is int,
        "Missing scheduled proposal count",
    )
    require(depth in (4, 7), "Unknown draft depth")
    if next_depth is None:
        next_depth = depth
    require(next_depth in (4, 7), "Unknown next draft budget")
    if call["requested_steps"] == next_depth:
        return draft_evidence.classify(call, mode, depth + 1)
    require(call["requested_steps"] == 0 and call["execution"] is None, "Unexpected draft path")
    n = call["num_reqs"]
    require(
        n > 0
        and len(call["scheduled"]) == len(call["is_prefilling"]) == n
        and min(call["scheduled"]) > 0
        and sum(call["scheduled"]) == call["width"] <= call["padded"]
        and any(call["is_prefilling"]) == call["has_prefill"],
        "Invalid context-only geometry",
    )
    if all(call["is_prefilling"]) and call["draft_tokens"] == 0 and not call["decode_graph_eligible"]:
        return "context"
    require(
        not call["has_prefill"]
        and call["scheduled"] == [depth + 1] * n
        and call["draft_tokens"] == depth * n
        and call["decode_graph_eligible"],
        "Unresolved mixed context-only call",
    )
    return "terminal"
