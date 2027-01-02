"""Mini-only renderer checks for single-user inert requests. No tool dispatch."""

from copy import deepcopy
from pathlib import Path

from tests.helpers.mini_cases import CHOICES, fixtures
from vllm_cdna2.io import digest, read
from vllm_cdna2.models.inkling2_mini.mini_frames import END, TEXT

EFFORT = {
    None: "0.9",
    "none": "0",
    "minimal": "0.1",
    "low": "0.2",
    "medium": "0.7",
    "high": "0.9",
    "xhigh": "0.99",
    "max": "0.99",
}
SYSTEM = 200002
USER = 200000


def render(body, tokenizer):
    """Use the installed HTTP request model and Inkling 2 renderer."""
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.renderers.inkling import InklingRenderer, _HfBackedTmlTokenizer

    request = ChatCompletionRequest.model_validate(deepcopy(body))
    params = request.build_chat_params(None, "auto").with_defaults(
        {"tools": [tool.model_dump() for tool in request.tools]} if request.tools else {}
    )
    renderer = InklingRenderer.__new__(InklingRenderer)
    renderer._is_inkling2 = True
    renderer._inkling_tokenizer = _HfBackedTmlTokenizer(tokenizer, split_special_tokens=True)
    return renderer._render(request.messages, params)


def effective(ids, tokenizer):
    """Read only the leading system effort frame, never a user or generation span."""
    values = []
    start = 0
    while start < len(ids) and ids[start] == SYSTEM:
        end = ids.index(END, start + 1)
        if ids[start + 1] == TEXT:
            directive = tokenizer.decode(ids[start + 2 : end]).split("\n\n")[0]
            key = "Thinking effort level: "
            if directive.startswith(key):
                values.append(directive[len(key) :])
        start = end + 1
    if len(values) != 1 or ids[start : start + 1] != [USER]:
        raise ValueError("Expected a single Mini effort before the user turn")
    return values[0]


def verify(body, tokenizer, ids):
    if not ids or render(body, tokenizer) != ids:
        raise ValueError("Missing or different Mini HTTP prompt IDs")
    value = effective(ids, tokenizer)
    requested = body.get("reasoning_effort")
    if requested not in EFFORT or value != EFFORT[requested]:
        raise ValueError("Unexpected Mini effort mapping")
    return dict(requested=requested, effective=value, prompt_count=len(ids), prompt_sha256=digest(ids))


def historical(tokenizer):
    """Check original budgets and prompt hashes before any diagnostic variations."""
    archive = fixtures()
    locks = read(Path(__file__).with_name("mini_locks.json"))
    for name in ("screening-6/low", "screening-6/none", *("tool/" + mode for mode in CHOICES)):
        body = archive[name]
        lock = locks[name + "/original"]
        ids = render(body, tokenizer)
        row = verify(body, tokenizer, ids)
        if (
            digest(body) != lock["request"]
            or body["max_tokens"] != lock["budget"]
            or row["prompt_count"] != lock["count"]
            or row["prompt_sha256"] != lock["prompt"]
        ):
            raise ValueError(f"Original Mini request changed for {name}")
        yield dict(row, case=name, budget=body["max_tokens"])


if __name__ == "__main__":
    import json

    from tests.helpers.inkling_api_preflight import _tokenizer

    tok = _tokenizer("/model")
    for result in historical(tok):
        print(json.dumps(result, sort_keys=True))
    bodies = fixtures()
    for mode in CHOICES:
        for effort in EFFORT:
            body = deepcopy(bodies["tool/" + mode])
            if effort is None:
                del body["reasoning_effort"]
            else:
                body["reasoning_effort"] = effort
            print(json.dumps(dict(mode=mode, **verify(body, tok, render(body, tok))), sort_keys=True))
