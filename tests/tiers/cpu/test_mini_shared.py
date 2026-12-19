from io import BytesIO
import json
from types import SimpleNamespace as NS

import pytest

from cdna2 import mini_kv_dspark as joint
from cdna2.io import digest
from scripts import mini_shared_check as check
from scripts.mini_headroom import WINDOW


@pytest.mark.parametrize("sampler", joint.SAMPLERS)
def test_shared_contract(monkeypatch, sampler):
    assert joint.SHARED_WINDOW == WINDOW
    model = NS(max_model_len=262928, logits_processors=None)
    spec = NS(method="dspark", draft_sample_method=sampler, target_model_config=model,
              model="mini", draft_model_config=NS(model="mini", max_model_len=262928),
              draft_load_config=None, target_parallel_config=NS(data_parallel_size=1))
    sched = NS(scheduler_cls=joint.SHARED_SCHEDULER, async_scheduling=True, async_scheduling_depth=2,
               enable_chunked_prefill=True, max_num_seqs=4, max_num_batched_tokens=4096)
    cache = NS(enable_prefix_caching=True, prefix_cache_retention_interval=16384)
    cfg = NS(speculative_config=spec, model_config=model, scheduler_config=sched, cache_config=cache)
    with pytest.raises(ValueError):
        joint.configure_admission(spec)
    monkeypatch.setattr(joint, "ARM", "bf16")
    joint.configure_admission(spec)
    assert model.logits_processors == ([joint.POLICY] if sampler == "probabilistic" else None)
    joint.validate_shared(cfg)
    for obj, key, bad in ((joint, "ARM", "int8"), (model, "max_model_len", 262912),
                          (sched, "scheduler_cls", None), (sched, "async_scheduling", False),
                          (sched, "async_scheduling_depth", 3), (sched, "enable_chunked_prefill", False),
                          (sched, "max_num_seqs", 5), (sched, "max_num_batched_tokens", 512),
                          (cache, "enable_prefix_caching", False), (cache, "prefix_cache_retention_interval", 0)):
        with monkeypatch.context() as patch, pytest.raises(ValueError):
            patch.setattr(obj, key, bad)
            joint.validate_shared(cfg)


def test_check_shared_clients(monkeypatch):
    inputs = dict(history=[1]*262144, turns=[[2]*512] + [[i]*32 for i in range(3, 13)])
    with pytest.raises(ValueError, match="fixtures"):
        list(check.cohorts(inputs))
    monkeypatch.setattr(check.study, "INPUTS", digest(inputs))
    monkeypatch.setattr(check.serve, "call", lambda path: dict(data=[dict(id="mini-campaign", max_model_len=262928)]))
    monkeypatch.setattr(check, "retrieve", lambda *_: [])
    seen = []

    def batch(items, seed, hits):
        assert hits == 262144 and all(item["max_tokens"] == 256 for item in items)
        seen.append((seed, [item["input_ids"][-1] for item in items]))
        return [dict(start=0, first=1, last=16, end=17, completion_tokens=256, finish="length") for _ in items]

    def snapshot():
        n = sum(len(ids) for _, ids in seen)
        return dict(prefill_count=n, decode_count=n, prefill_sum=n, decode_sum=n*15, steps=n*100,
                    proposed=n*700, verified=n*700, accepted=n*155,
                    **{f"pos{i}": k*n for i, k in enumerate((90, 65, 0, 0, 0, 0, 0))})

    monkeypatch.setattr(check.bench, "batch", batch)
    monkeypatch.setattr(check, "counters", snapshot)
    result = check.check(inputs, None)
    assert seen == [(121700, [2]), (121705, [3]), (121705, [4, 5, 6, 7]),
                    (121706, [8]), (121706, [9, 10, 11, 12])]
    four = result["metrics"]["4"]
    assert four["requests"] == four["capped"] == 8 and four["decode_tps"] == 17
    assert four["aggregate_tps"] == 1024/17 and four["emitted_per_step"] == 2.55 and four["slowest_tps"] == 17


def test_reject_preemption(monkeypatch):
    monkeypatch.setattr(check.urllib.request, "urlopen", lambda *a, **kw: BytesIO(
        b'vllm:num_preemptions_total{model_name="mini-campaign"} 1.0\n'))
    with pytest.raises(ValueError, match="Preemption"):
        check.counters()


@pytest.mark.parametrize("miss", [False, True])
def test_sampled_retrieval(monkeypatch, miss):
    inputs = dict(history=[1]*262144, needles={k: [i]*512 for i, k in enumerate(check.NEEDLES, 2)})
    hits = iter([0, 245760 if miss else 262144, 262144, 262624])
    answers = iter(["Q7X9", "R3N8", "M2K5", "Q7X9"])

    def fetch(req, timeout):
        body = json.loads(req.data)
        assert body["temperature"] == 1 and not body["ignore_eos"] and body["seed"] == 7
        row = dict(prompt_token_ids=body["prompt"], prompt_tokens=len(body["prompt"]), cached_tokens=next(hits),
                   output_token_ids=[1], completion_tokens=1, finish="stop", first=check.time.perf_counter())
        return BytesIO(json.dumps(row).encode())

    monkeypatch.setattr(check.urllib.request, "urlopen", fetch)
    monkeypatch.setattr(check.dspark_device, "parse", lambda response, *a, **kw: json.load(response))
    monkeypatch.setattr(check, "answer", lambda *_: (next(answers), {}))
    if miss:
        with pytest.raises(ValueError, match="prefix hit"):
            check.retrieve(inputs, None)
    else:
        assert [r["hits"] for r in check.retrieve(inputs, None)] == [0, 262144, 262144, 262624]
