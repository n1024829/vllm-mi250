"""CPU contract for the four-request graph correctness check."""

from types import SimpleNamespace as NS

import pytest

from scripts import nano_c4_graph as c4
from scripts.nano_inputs import INPUTS
from vllm_cdna2.io import read


@pytest.mark.parametrize("cold", [True, False])
@pytest.mark.parametrize("fault", [None, "body", "head", "smaller", "score"])
def test_four_real_completions_and_exact_replay_counts(monkeypatch, cold, fault):
    expected = read(INPUTS / "original.json")["cases"]
    graph = NS(body_replays=dict.fromkeys(range(1, 5), 8), head_replays=dict.fromkeys(range(1, 5), 7))
    prompts = {}
    monkeypatch.setattr(c4.worker, "sampling", lambda n, ignore_eos: n)

    def add(request, prompt, cap):
        assert cap == 8
        prompts[request] = prompt["prompt_token_ids"]

    def step():
        graph.body_replays[4] += 7 - cold - (fault == "body")
        graph.head_replays[4] += 7 - cold - (fault == "head")
        graph.body_replays[2] += int(fault == "smaller")
        batch = []
        for request, prompt in prompts.items():
            row = expected[request.split("-")[1]]
            scores = [
                {t: NS(logprob=s + int(fault == "score"))} for t, s in zip(row["tokens"], row["scores"])
            ]
            out = NS(token_ids=row["tokens"], logprobs=scores, finish_reason=row["finish"])
            batch.append(NS(request_id=request, prompt_token_ids=prompt, outputs=[out], finished=True))
        prompts.clear()
        return batch

    engine = NS(add_request=add, has_unfinished_requests=lambda: bool(prompts), step=step)
    if fault:
        with pytest.raises(ValueError, match="replay counts|Different scores"):
            c4.check_batch(engine, graph, expected, cold=cold)
    else:
        result = c4.check_batch(engine, graph, expected, cold=cold)
        assert result["order"][0] == ("english" if cold else "maths")
        assert result["head_replays"] == result["body_replays"] == 7 - cold
        assert result["max_error"] == 0
