# SPDX-License-Identifier: Apache-2.0
"""The original optional TP8 Small mixed-length gate on the current backend."""
import os
from pathlib import Path

from cdna2.io import read
from cdna2.models import git_blob_id, models
from cdna2.plugin import probe


def test_mixed_length_batch(gfx90a):
    from vllm import LLM, SamplingParams

    assert len(gfx90a[1]) == 8, "Expose eight gfx90a dies for the Small checkpoint gate"
    root = Path(os.environ["INKLING2_CHECKPOINT"]).resolve()
    locked = models()["thinkingmachines/Inkling-2-Small"]
    config = read(root / "config.json")
    assert all(config[key] == value for key, value in locked["config"].items())
    for asset in locked["assets"]:
        if asset["name"] in ("hf_quant_config.json", "model.safetensors.index.json"):
            assert git_blob_id((root / asset["name"]).read_bytes()) == asset["git_blob"]
    shards = set(read(root / "model.safetensors.index.json")["weight_map"].values())
    assert shards and all((root / shard).is_file() for shard in shards)
    assert probe()["models"]["Inkling2ForConditionalGeneration"] == "cdna2_inkling.model"
    engine = LLM(model=str(root), tensor_parallel_size=8, distributed_executor_backend="mp",
                 model_impl="vllm", enforce_eager=True, disable_custom_all_reduce=True,
                 enable_extensible_kv_cache=False, enable_prefix_caching=False, max_model_len=4096,
                 max_num_seqs=16, max_num_batched_tokens=512, limit_mm_per_prompt={"image": 0})
    prompts = [{"prompt_token_ids": [151 + i, 181 + i] * size + [200 + i]}
               for i, size in enumerate((32, 510, 513, 630))]
    params = SamplingParams(temperature=0, max_tokens=1, logprobs=8)
    singles = [engine.generate([p], params, use_tqdm=False)[0] for p in prompts]
    for prompt, ref, obs in zip(prompts, singles, engine.generate(prompts, params, use_tqdm=False), strict=True):
        assert ref.prompt_token_ids == obs.prompt_token_ids == prompt["prompt_token_ids"]
        token, = ref.outputs[0].token_ids
        actual, = obs.outputs[0].token_ids
        assert actual == token
        assert abs(ref.outputs[0].logprobs[0][token].logprob - obs.outputs[0].logprobs[0][token].logprob) < .10
