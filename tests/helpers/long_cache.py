















from vllm_cdna2.models.inkling2_mini.mini_frames import END, EOS, MODEL, TEXT, summary


def answer(tokenizer, choice):
    ids = choice["token_ids"]
    finished = choice["finish_reason"] == "stop" and ids[-2:] == [END, EOS]
    frame = summary(dict(choices=[dict(choice, message={})]))
    visible = ""
    if finished and frame["state"] == "ended" and not frame["malformed"] and not frame["raw_calls"]:
        # Decode visible text only, never a reasoning span.
        for i, token in enumerate(ids):
            if token == TEXT and i and ids[i-1] == MODEL:
                visible += tokenizer.decode(ids[i+1:ids.index(END, i+1)])
    return visible.strip(), frame
