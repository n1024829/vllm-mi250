import torch

from tests.helpers.dspark_pair import require
from tests.helpers.held_out import correct
from tests.helpers.long_cache import answer
from vllm_cdna2.io import digest
from vllm_cdna2.models.inkling2_mini.mini_frames import END, EOS, MODEL, THINK

ARMS = ("baseline", "direct", "no-reopen")


def generate(model, prompt, cap, arm):
    """Simulate native zero-budget END forcing and two possible THINK masks."""
    require(arm in ARMS, "Unknown mask")
    cache = None
    output, interventions = [], []
    while len(output) < cap:
        inputs = output[-1:] if output else prompt
        step = model.model.language_model(input_ids=torch.tensor([inputs]), cache=cache, use_cache=True)
        cache = step.cache
        scores = model.logit_softcap(model.lm_head(step.last_hidden_state[0, -1]).float())
        require(cache is not None and scores.ndim == 1 and scores.isfinite().all(), "Bad CPU step")
        if output[-1:] == [THINK]:
            token = END
        else:
            if arm == "direct" or (arm == "no-reopen" and THINK in output):
                if int(scores.argmax()) == THINK:
                    interventions.append(len(output))
                scores[THINK] = -torch.inf
            token = int(scores.argmax())
        output.append(token)
        if token == EOS:
            break
        if len(output) % 32 == 0:
            print(len(output), "tokens", flush=True)
    return output, interventions


def measure(tokenizer, key, body, prompt, arm, ids, interventions, expected):
    require(
        0 < len(ids) <= body["max_tokens"] and (ids[-1] == EOS or len(ids) == body["max_tokens"]),
        "Unexpected stop",
    )
    choice = dict(token_ids=ids, finish_reason="stop" if ids[-1] == EOS else "length")
    text, frame = answer(tokenizer, choice)
    complete = bool(text) and frame["reasoning_count"] == 0
    return dict(
        case=key,
        arm=arm,
        request_sha256=digest(body),
        prompt_sha256=digest(prompt),
        max_tokens=body["max_tokens"],
        generated=len(ids),
        generated_sha256=digest(ids),
        finish=choice["finish_reason"],
        mask_changes=interventions,
        empty_loop=ids == ([MODEL, THINK, END] * ((len(ids) + 2) // 3))[: len(ids)],
        thinking_blocks=frame["thinking_blocks"],
        reasoning_tokens=frame["reasoning_count"],
        first_text=frame["first_text"],
        finished_text_chars=len(text),
        raw_calls=frame["raw_calls"],
        malformed=frame["malformed"],
        complete=complete,
        content_match=correct(text, expected) if complete else None,
    )
