"""Exercise the benchmark's request and timing rules without loading a model."""

from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch


class Engine:
    def __init__(self, drift):
        self.drift = drift
        self.calls = 0
        self.live = False

    def add_request(self, request_id, inputs, sampling):
        assert sampling.max_tokens == 64 and sampling.logprobs is None
        self.calls += 1
        self.request_id = request_id
        self.prompt = inputs["prompt_token_ids"]
        self.tokens = []
        self.live = True

    def has_unfinished_requests(self):
        return self.live

    def step(self):
        self.tokens.append(2 if self.tokens else 7 + int(self.drift and self.calls > 1))
        self.live = len(self.tokens) == 1
        out = NS(token_ids=self.tokens, finish_reason=None if self.live else "stop")
        return [
            NS(
                request_id=self.request_id,
                prompt_token_ids=self.prompt,
                outputs=[out],
                finished=not self.live,
            )
        ]


@pytest.mark.parametrize("drift", [False, True])
def test_greedy_repeats(monkeypatch, tmp_path, drift):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from vllm_cdna2.models.mistral5_nano import ordered_bench as bench

    engine = Engine(drift)
    target = NS(model=NS(observer=None), draft=False)
    params = NS(clone=NS)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(bench, "clear_state", lambda *_: 72)
    monkeypatch.setattr(bench, "perf_counter", iter(range(100)).__next__)
    args = engine, target, params, "study", tmp_path
    with pytest.raises(ValueError, match="short request"):
        bench.measure(*args, cap=128)
    if drift:
        with pytest.raises(ValueError, match="Repeat drift"):
            bench.measure(*args)
    else:
        records = bench.measure(*args)
        assert len(records) == 6
        assert all(r["decode_tps"] == 1 and r["ttft"] == 1 for r in records)
