from io import BytesIO
import json
from threading import Barrier
from types import SimpleNamespace as NS

import pytest

from cdna2 import mini_kv_dspark as joint
from cdna2.io import read
from cdna2.mini_frames import END, EOS, MODEL, TEXT
from scripts import mini_final as final


def test_independent_profile(monkeypatch):
    spec = NS(method="dspark", draft_sample_method="probabilistic")
    sched = NS(scheduler_cls=None, async_scheduling=True, async_scheduling_depth=2,
               enable_chunked_prefill=True, max_num_seqs=2, max_num_batched_tokens=4096,
               max_num_scheduled_tokens=4096, long_prefill_token_threshold=64,
               long_prefill_token_threshold_adaptive=False)
    cache = NS(enable_prefix_caching=True, prefix_cache_retention_interval=0, gpu_memory_utilization=.92)
    cfg = NS(speculative_config=spec, model_config=NS(max_model_len=262928),
             scheduler_config=sched, cache_config=cache)
    monkeypatch.setattr(joint, "ARM", "bf16")
    joint.validate_chats(cfg)
    for obj, key, bad in ((spec, "draft_sample_method", "greedy"), (cache, "enable_prefix_caching", False),
                          (cache, "prefix_cache_retention_interval", 16384), (cache, "gpu_memory_utilization", .99),
                          (sched, "scheduler_cls", joint.SHARED_SCHEDULER), (sched, "max_num_seqs", 4),
                          (sched, "max_num_batched_tokens", 128), (sched, "async_scheduling_depth", 3),
                          (sched, "max_num_scheduled_tokens", 128), (sched, "long_prefill_token_threshold", 128),
                          (sched, "long_prefill_token_threshold", 0), (sched, "long_prefill_token_threshold_adaptive", True),
                          (joint, "ARM", "int8")):
        with monkeypatch.context() as patch, pytest.raises(ValueError, match="independent"):
            patch.setattr(obj, key, bad)
            joint.validate_chats(cfg)


def test_worker_logging(tmp_path):
    config = read(final.worker_logging(tmp_path))
    for name in ("vllm", "cdna2.dspark_worker"):
        logger = config["loggers"][name]
        assert logger["level"] == "INFO"
        assert [config["handlers"][k]["stream"] for k in logger["handlers"]] == ["ext://sys.stdout"]


def test_server_identity():
    log = ("Mini DSpark loaded with probabilistic drafting, standard rejection, seven proposals, "
           "BF16 KV, logits shape [2, 7, 200058], packed verifier True\nGPU KV cache size: 1,123,456 tokens")
    assert final.startup(log) == 1123456
    for invalid in ("probabilistic", "[2,", "200058", "True"):
        with pytest.raises(ValueError):
            final.startup(log.replace(invalid, "wrong"))


def test_client_stream(monkeypatch):
    def fetch(req, timeout):
        body = json.loads(req.data)
        assert timeout == 120 and body["temperature"] == body["top_p"] == 1
        assert body["max_tokens"] == 512 and body["stream"] and not body["ignore_eos"]
        events = [dict(choices=[dict(index=0, prompt_token_ids=body["prompt"], token_ids=[2])]),
                  dict(choices=[dict(index=0, token_ids=[EOS], finish_reason="stop")]),
                  dict(choices=[], usage=dict(completion_tokens=2, prompt_tokens=3,
                                              prompt_tokens_details=dict(cached_tokens=1)))]
        return BytesIO(("".join("data: "+json.dumps(e)+"\n" for e in events)+"data: [DONE]\n").encode())

    monkeypatch.setattr(final.urllib.request, "urlopen", fetch)
    row = final.query(dict(prompt=[1], solo=[3, END]), 0, "solo", Barrier(1))
    assert row["cached_tokens"] == 1 and row["output_token_ids"] == [2, EOS]


@pytest.mark.parametrize("fault", [None, "evict", "answer", "preemption", "serial"])
def test_one_final_run(tmp_path, monkeypatch, fault):
    monkeypatch.setattr(final, "HISTORY", 32)
    cases = [dict(prompt=[i]*31 + [END], burst=[i+5, END]) for i in range(2)]
    cases[0]["solo"] = [99, END]
    monkeypatch.setattr(final.serve, "call", lambda path: dict(data=[dict(id=final.serve.MODEL, max_model_len=262928)]))
    seen = []

    def query(case, lane, phase, barrier):
        barrier.wait(timeout=5)
        seen.append((phase, lane))
        cold = phase == "cold"
        hits = 0 if cold or (lane == 1 and fault == "evict") else 32
        start = lane*2 if fault == "serial" else 0
        return dict(output_token_ids=[MODEL, TEXT, lane, END, EOS], finish="stop", completion_tokens=5,
                    prompt_tokens=32 if cold else 34, cached_tokens=hits, start=start, first=start+1,
                    last=start+2, end=start+2)

    def snapshot():
        n = len(seen)
        return dict(prefill_count=n, decode_count=n, prefill_sum=n, decode_sum=n, steps=n, proposed=n*7,
                    verified=n*7, accepted=n, preemptions=int(fault == "preemption"),
                    **{f"pos{i}": n if i == 0 else 0 for i in range(7)})

    monkeypatch.setattr(final, "query", query)
    monkeypatch.setattr(final, "counters", snapshot)
    tokenizer = NS(decode=lambda ids: "bad" if fault == "answer" else final.CODES[ids[0]])
    result = final.run(cases, tokenizer, tmp_path)
    assert seen[:3] == [("cold", 0), ("cold", 1), ("solo", 0)]
    assert sorted(seen[3:]) == [("burst", 0), ("burst", 1)]
    assert result["chats_per_replica"] == 2 and result["replicas_tested"] == 1
    assert result["passed"] is (fault is None)
    assert result["burst"]["median_tps"] == 4
    assert "output_token_ids" not in json.dumps(read(tmp_path/"report.json"))
    cases[1]["prompt"] = cases[0]["prompt"]
    with pytest.raises(ValueError, match="independent"):
        final.validate(cases)
