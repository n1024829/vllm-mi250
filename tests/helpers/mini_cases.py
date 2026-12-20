"""Immutable Mini chat fixtures and diagnostic variations. Never invoke a tool."""

from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from vllm_cdna2 import serve
from vllm_cdna2.io import read
from vllm_cdna2.models.inkling2_mini.mini_frames import CALL, END, EOS, MODEL, TEXT, THINK

MARKERS = {
    MODEL: "model",
    TEXT: "text",
    THINK: "thinking",
    END: "end",
    EOS: "eos",
    CALL: "call",
    200000: "user",
    200002: "system",
    200024: "xml",
}
CHOICES = ("none", "auto", "required", "named")
ANSWERS = ("screening-5/none", "tool/none")
CONTROLS = (*ANSWERS, "screening-5/low", "screening-6/low", "tool/named")
ARMS = ("answer-first", "minimal")


def fixtures():
    """Intercept application exactly at the transport boundary, including seed."""
    items = {}
    for effort in ("none", "low"):
        for group in ("screening", "confirmation"):
            bodies = []

            def capture(path, body, timeout):
                assert path == "/v1/chat/completions"
                bodies.append(body)
                return {"choices": [dict(message={}, finish_reason="length")]}

            with patch.object(serve, "call", capture):
                rows = serve.application(group, effort=effort)
            for row, body in zip(rows, bodies, strict=True):
                items[row["case"] + "/" + effort] = body
    tool = read(Path(__file__).parents[1] / "model/api_requests.json")["tool"]
    for mode in CHOICES:
        selection = (
            mode if mode != "named" else dict(type="function", function=dict(name="get_helium_symbol"))
        )
        items["tool/" + mode] = dict(deepcopy(tool), model=serve.MODEL, tool_choice=selection)
    return items


def candidate(body, arm):
    result = deepcopy(body)
    if arm == "answer-first":
        result["messages"].append({"role": "assistant", "content": ""})
        result.update(continue_final_message=True, add_generation_prompt=False)
    elif arm == "minimal":
        result.update(reasoning_effort="minimal")
    else:
        raise ValueError("Unknown diagnostic")
    return result


def difference(left, right):
    """Compare locally. Do not disclose non-structural token IDs."""

    def describe(x, i):
        return MARKERS.get(x[i], "payload") if i < len(x) else "exhausted"

    def change(i):
        return dict(index=i, left=describe(left, i), right=describe(right, i))

    indexes = [
        i for i in range(max(len(left), len(right))) if i >= min(len(left), len(right)) or left[i] != right[i]
    ]
    structural = next(
        (change(i) for i in indexes if describe(left, i) != "payload" or describe(right, i) != "payload"),
        None,
    )
    return dict(first=change(indexes[0]) if indexes else None, structural=structural)
