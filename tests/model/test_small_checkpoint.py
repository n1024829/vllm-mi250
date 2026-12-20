# SPDX-License-Identifier: Apache-2.0
"""The original optional TP8 Small mixed-length gate on the current backend."""

import os
from pathlib import Path

import pytest

from vllm_cdna2.catalog import git_blob_id, models
from vllm_cdna2.io import read, save
from vllm_cdna2.layouts import estimate, rank_evidence, small_snapshot
from vllm_cdna2.plugin import probe


def test_mixed_length_batch(gfx90a):
    from vllm import LLM, SamplingParams

    assert len(gfx90a[1]) == 8, "Expose eight gfx90a dies for the Small checkpoint gate"
    root = Path(os.environ["INKLING2_CHECKPOINT"]).resolve()
    locked = models()["thinkingmachines/Inkling-2-Small"]
    evidence = small_snapshot(root)
    if os.getenv("VLLM_CDNA2_TEST_RESULTS"):
        save(
            Path(os.environ["VLLM_CDNA2_TEST_RESULTS"]) / "small-preflight.json",
            dict(evidence, estimate=estimate()),
        )
    config = read(root / "config.json")
    assert all(config[key] == value for key, value in locked["config"].items())
    for asset in locked["assets"]:
        if asset["name"] in ("hf_quant_config.json", "model.safetensors.index.json"):
            assert git_blob_id((root / asset["name"]).read_bytes()) == asset["git_blob"]
    shards = set(read(root / "model.safetensors.index.json")["weight_map"].values())
    assert shards and all((root / shard).is_file() for shard in shards)
    assert probe()["models"]["Inkling2ForConditionalGeneration"] == "vllm_cdna2.models.inkling2.backend.model"
    engine = LLM(
        model=str(root),
        tensor_parallel_size=8,
        distributed_executor_backend="mp",
        model_impl="vllm",
        enforce_eager=True,
        disable_custom_all_reduce=True,
        enable_extensible_kv_cache=False,
        enable_prefix_caching=False,
        max_model_len=4096,
        max_num_seqs=16,
        max_num_batched_tokens=512,
        limit_mm_per_prompt={"image": 0},
    )
    loaded = engine.apply_model(rank_evidence)
    assert sorted(r["rank"] for r in loaded) == list(range(8))
    checks = []
    prompts = [
        {"prompt_token_ids": [151 + i, 181 + i] * size + [200 + i]}
        for i, size in enumerate((32, 510, 513, 630))
    ]
    params = SamplingParams(temperature=0, max_tokens=1, logprobs=8)
    singles = [engine.generate([p], params, use_tqdm=False)[0] for p in prompts]
    for prompt, ref, obs in zip(
        prompts, singles, engine.generate(prompts, params, use_tqdm=False), strict=True
    ):
        assert ref.prompt_token_ids == obs.prompt_token_ids == prompt["prompt_token_ids"]
        (token,) = ref.outputs[0].token_ids
        (actual,) = obs.outputs[0].token_ids
        checks.append(
            dict(
                length=len(obs.prompt_token_ids),
                token=token,
                observed=actual,
                solo=ref.outputs[0].logprobs[0][token].logprob,
                mixed=obs.outputs[0].logprobs[0][actual].logprob,
            )
        )
    after = engine.apply_model(rank_evidence)
    if os.getenv("VLLM_CDNA2_TEST_RESULTS"):
        save(
            Path(os.environ["VLLM_CDNA2_TEST_RESULTS"]) / "small-live.json",
            dict(load=loaded, after=after, checks=checks),
        )
    assert sorted(r["rank"] for r in after) == list(range(8))
    assert all(c["token"] == c["observed"] and abs(c["solo"] - c["mixed"]) < 0.10 for c in checks), checks


pytestmark = pytest.mark.multi_gpu
