"""Full-checkpoint Mini qualification through the same CLI and HTTP API used to serve."""
import os
from pathlib import Path
from tempfile import mkdtemp

import pytest

from cdna2 import isolation, serve
from cdna2.io import read, save
from cdna2.models import MINI, model_shape, models


@pytest.fixture(scope="class")
def server(request, pytestconfig, checkpoint, gfx90a, tmp_path_factory):
    tp = pytestconfig.getoption("--tp")
    assert len(gfx90a[1]) >= tp, f"TP{tp} requires {tp} visible gfx90a dies"
    trial = dict(runtime="plugin", checkpoint=str(checkpoint), shape=model_shape(models()[MINI]),
                 tp=tp, prefix_cache=request.cls.cached, api_validation=True)
    name = f"mini-tp{tp}-cache{int(request.cls.cached)}"
    parent = os.getenv("CDNA2_TEST_RESULTS")
    out = Path(mkdtemp(prefix=name + "-", dir=parent)) if parent else tmp_path_factory.mktemp(name)
    with serve.serving(trial, out) as dispatch:
        info = serve.call("/server_info?config_format=json")["vllm_config"]
        save(out / "server-info.json", info)
        parallel = info["parallel_config"]
        assert parallel["tensor_parallel_size"] == parallel["world_size"] == tp
        assert parallel["pipeline_parallel_size"] == parallel["data_parallel_size"] == 1
        assert [w["rank"] for w in dispatch["workers"]] == list(range(tp))
        assert info["cache_config"]["enable_prefix_caching"] is request.cls.cached
        yield out, info


def complete(ids):
    response = serve.call("/v1/completions", {"model": serve.MODEL, "prompt": ids,
                          "temperature": 0, "seed": 7, "max_tokens": 1, "ignore_eos": True,
                          "add_special_tokens": False, "return_token_ids": True, "logprobs": 1})
    choice, = response["choices"]
    assert choice["prompt_token_ids"] == ids and choice["finish_reason"] == "length"
    token, = choice["token_ids"]
    score, = choice["logprobs"]["token_logprobs"]
    usage = response["usage"]
    assert usage["prompt_tokens"] == len(ids) and usage["completion_tokens"] == 1
    return token, score, usage["prompt_tokens_details"]["cached_tokens"]


class PrefixControls:
    def test_cache_replay_suffix_and_reset(self, server):
        _, info = server
        block = info["cache_config"]["block_size"]
        for length in (130, 1023, 1024, 1025):
            assert serve.call("/reset_prefix_cache", {})["success"]
            ids = list(range(2, length + 2))
            token, lp, hits = complete(ids)
            assert hits == 0
            expected = ((length - 1) // block) * block if self.cached else 0
            replay = complete(ids)
            assert replay[0] == token and abs(replay[1] - lp) < .10 and replay[2] == expected
            assert complete(ids[:-1] + [4001])[2] == expected
            after = complete(ids)
            assert after[0] == token and abs(after[1] - lp) < .10 and after[2] == expected
            assert serve.call("/reset_prefix_cache", {})["success"]
            assert complete(ids)[2] == 0


class TestMini(PrefixControls):
    cached = False

    def test_chat_tool_and_json(self, server, checkpoint):
        from inkling_helpers.inkling_api_contract import validate_chat
        from inkling_helpers.inkling_api_preflight import prepare, validate_live_json, validate_live_tool

        out, _ = server
        requests = read(Path(__file__).with_name("api_requests.json"))
        for name, payload in requests.items():
            payload["model"] = serve.MODEL
            save(out / f"{name}-request.json", payload)
        preflight = out / "api-preflight.json"
        prepare(str(checkpoint), out / "json-request.json", preflight)
        for name, payload in requests.items():
            save(out / f"{name}.json", serve.call("/v1/chat/completions", payload, timeout=300))
        validate_chat(out / "chat.json")
        validate_live_tool(str(checkpoint), out / "tool.json")
        validate_live_json(str(checkpoint), out / "json.json", preflight)

    def test_decode_matches_teacher_prefill_and_stream(self, server):
        prompt = list(range(2, 130))
        generated, = serve.greedy_batch([prompt])
        ids = generated["token_ids"]
        scores, top = serve.teacher([prompt + ids], details=True)[0]
        for i, (token, score) in enumerate(zip(ids, generated["logprobs"], strict=True), len(prompt) - 1):
            assert top[i][0][0] == token and abs(scores[i] - score) < .02
        stream = serve.stream_request(prompt, len(ids), "full-model")
        assert stream["status"] == "pass" and stream["output_token_ids"] == ids

    def test_batch_isolation(self, server):
        alpha, beta = isolation.seeds(serve.prompt_tokens)
        target, partner = isolation.inputs(alpha, beta, (65, 65))["AB"]
        for row in isolation.greedy_checks(serve.greedy_batch, target, partner):
            assert row["verdict"] == "pass", row
        for row in isolation.matrix(serve.teacher, alpha, beta, server[0],
                                    geometries=[(65, 65), (65, 1025), (1025, 65)], repetitions=1):
            assert row["verdict"] == "pass", row

    def test_chunked_prefill_single_vs_batch(self, server):
        # Upstream ARM D prompt IDs and order. Compare the selected token
        # and its score over HTTP on the cache-off plugin serving path.
        sizes = (32, 510, 513, 630, 1023, 1024, 1025)
        prompts = [[151 + i, 181 + i] * size + [200 + i] for i, size in enumerate(sizes)]
        singles = [serve.greedy_batch([prompt], max_tokens=1)[0] for prompt in prompts]
        batch = serve.greedy_batch(prompts, max_tokens=1)
        rows = [isolation.compare_continuations(f"chunked-{len(prompt)}", solo, batched)
                for prompt, solo, batched in zip(prompts, singles, batch, strict=True)]
        save(server[0] / "chunked-prefill.json", rows)
        assert all(row["verdict"] == "pass" for row in rows), [
            (row["case"], row["position"], row["max_difference"]) for row in rows if row["verdict"] != "pass"
        ]

    def test_checkpoint_tokenizer_payload_framing(self, checkpoint):
        from transformers import AutoTokenizer
        from vllm.renderers.inkling import _HfBackedTmlTokenizer

        tokenizer = _HfBackedTmlTokenizer(AutoTokenizer.from_pretrained(checkpoint, local_files_only=True),
                                          split_special_tokens=True)
        end = tokenizer.encode_special("<|end_message|>")
        assert end == 200010 and end not in tokenizer.encode_text("<|end_message|>")

    def test_application_prompts(self, server):
        for group in ("screening", "confirmation"):
            for row in serve.application(group):
                assert row["verdict"] == "pass", row


class TestMiniPrefixCache(PrefixControls):
    cached = True
