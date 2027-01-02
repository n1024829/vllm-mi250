"""Full-checkpoint Mini qualification through the same CLI and HTTP API used to serve."""

import os
from pathlib import Path
from tempfile import mkdtemp

import pytest

from vllm_cdna2 import isolation, recall, serve
from vllm_cdna2.catalog import MINI, model_shape, models
from vllm_cdna2.io import append, read, save, sha
from vllm_cdna2.models.inkling2_mini import mini_frames, parity_check


@pytest.fixture(scope="class")
def server(request, pytestconfig, checkpoint, gfx90a, tmp_path_factory):
    tp = pytestconfig.getoption("--tp")
    assert len(gfx90a[1]) >= tp, f"TP{tp} requires {tp} visible gfx90a dies"
    trial = dict(
        runtime="plugin",
        checkpoint=str(checkpoint),
        shape=model_shape(models()[MINI]),
        tp=tp,
        prefix_cache=request.cls.cached,
        api_validation=True,
        mode=pytestconfig.getoption("--mini-mode"),
    )
    name = f"mini-tp{tp}-cache{int(request.cls.cached)}"
    parent = os.getenv("VLLM_CDNA2_TEST_RESULTS")
    out = Path(mkdtemp(prefix=name + "-", dir=parent)) if parent else tmp_path_factory.mktemp(name)
    with serve.serving(trial, out) as dispatch:
        info = serve.call("/server_info?config_format=json")["vllm_config"]
        save(out / "server-info.json", info)
        parallel = info["parallel_config"]
        assert parallel["tensor_parallel_size"] == parallel["world_size"] == tp
        assert parallel["pipeline_parallel_size"] == parallel["data_parallel_size"] == 1
        assert [w["rank"] for w in dispatch["workers"]] == list(range(tp))
        assert info["cache_config"]["enable_prefix_caching"] is request.cls.cached
        offset = (out / "logs/server.log").stat().st_size
        yield out, info
        if trial["mode"] == "decode-graph":
            counts = serve.graph_counts(
                (out / "logs/server.log").read_bytes()[offset:].decode(errors="replace")
            )
            dispatch.update(full_graph_counts=counts, graph_replay_verified=counts.get("1", 0) >= 2)
            save(out / "dispatch.json", dispatch)
            assert dispatch["graph_replay_verified"], counts


def complete(ids):
    response = serve.call(
        "/v1/completions",
        {
            "model": serve.MODEL,
            "prompt": ids,
            "temperature": 0,
            "seed": 7,
            "max_tokens": 1,
            "ignore_eos": True,
            "add_special_tokens": False,
            "return_token_ids": True,
            "logprobs": 1,
        },
    )
    (choice,) = response["choices"]
    assert choice["prompt_token_ids"] == ids and choice["finish_reason"] == "length"
    (token,) = choice["token_ids"]
    (score,) = choice["logprobs"]["token_logprobs"]
    usage = response["usage"]
    assert usage["prompt_tokens"] == len(ids) and usage["completion_tokens"] == 1
    return token, score, usage["prompt_tokens_details"]["cached_tokens"]


class PrefixControls:
    def test_lower_effort_application(self, server):
        """Repeat the exact tasks with effort none on both fresh cache configurations."""
        out, _ = server
        failures = []
        for group in ("screening", "confirmation"):
            for index in range(len(read(serve.DATA / "prompts.json")[group])):
                (row,) = serve.application(group, only=index, effort="none")
                append(out / "effort-none.jsonl", row)
                if row["verdict"] != "pass":
                    failures.append(row["case"])
        assert not failures, failures

    def test_cache_replay_suffix_and_reset(self, server):
        out, info = server
        block = serve.mini_cache_alignment(info["cache_config"]) if self.cached else None
        for length in (130, 1023, 1024, 1025):
            assert serve.call("/reset_prefix_cache", {})["success"]
            ids = list(range(2, length + 2))
            token, lp, hits = complete(ids)
            assert hits == 0
            expected = ((length - 1) // block) * block if self.cached else 0
            replay = complete(ids)
            append(
                out / "components.jsonl",
                dict(
                    length=length,
                    alignment=block,
                    expected=expected,
                    replay=replay[2],
                    first=hits,
                    token_match=replay[0] == token,
                    score_difference=abs(replay[1] - lp),
                ),
            )
            assert replay[0] == token and abs(replay[1] - lp) < 0.10 and replay[2] == expected
            assert complete(ids[:-1] + [4001])[2] == expected
            after = complete(ids)
            assert after[0] == token and abs(after[1] - lp) < 0.10 and after[2] == expected
            assert serve.call("/reset_prefix_cache", {})["success"]
            assert complete(ids)[2] == 0


class TestMini(PrefixControls):
    cached = False

    if os.environ.get("VLLM_CDNA2_DIAGNOSTIC_SCORES"):

        def test_independent_scores(self, server):
            self.compare_independent_scores(server, os.environ["VLLM_CDNA2_DIAGNOSTIC_SCORES"])

    def compare_independent_scores(self, server, path):
        data = read(path)
        assert data.get("diagnostic") is True
        out, _ = server
        results = serve.compare_oracle(path, models()[MINI]["revision"], diagnostic=True)
        save(out / "score.json", {"scores_sha256": sha(path), "checks": results})
        assert {r["stage"] for r in results} == {"independent_teacher_forcing", "independent_greedy"}
        assert all(r["verdict"] == "pass" for r in results), [
            (r["case"], r["stage"], r.get("max_difference"), r.get("position"))
            for r in results
            if r["verdict"] != "pass"
        ]

    if os.environ.get("VLLM_CDNA2_REFERENCE_SCORES"):

        def test_reviewed_scores(self, server):
            from vllm_cdna2.oracle import reviewed

            path = Path(os.environ["VLLM_CDNA2_REFERENCE_SCORES"])
            assert sha(path) == os.environ["VLLM_CDNA2_REFERENCE_SHA256"]
            reviewed(read(path))
            checks = serve.compare_oracle(path, models()[MINI]["revision"])
            save(server[0] / "reference.json", dict(scores_sha256=sha(path), checks=checks))
            assert all(r["verdict"] == "pass" for r in checks)

    def test_chat_tool_and_json(self, server, checkpoint):
        from tests.helpers.inkling_api_contract import validate_chat
        from tests.helpers.inkling_api_preflight import prepare, validate_live_json, validate_live_tool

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

    @pytest.mark.parametrize("mode", ["required", "named", "auto", "none"])
    def test_tool_choice(self, mode, server, checkpoint):
        from tests.helpers.inkling_api_contract import tool_choice
        from tests.helpers.inkling_api_preflight import _tokenizer
        from tests.helpers.mini_effort import verify

        payload = read(Path(__file__).with_name("api_requests.json"))["tool"]
        selected = (
            {"type": "function", "function": {"name": "get_helium_symbol"}} if mode == "named" else mode
        )
        payload.update(model=serve.MODEL, tool_choice=selected)
        result = serve.call("/v1/chat/completions", payload, timeout=300)
        save(server[0] / f"choice-{mode}.json", result)
        save(
            server[0] / f"choice-{mode}-frames.json",
            dict(mini_frames.summary(result), contract=mini_frames.CONTRACT),
        )
        tokenizer = _tokenizer(str(checkpoint))
        effort = verify(payload, tokenizer, result.get("prompt_token_ids"))
        save(server[0] / f"choice-{mode}-effort.json", effort)
        evidence = tool_choice(result, tokenizer, mode)
        save(server[0] / f"choice-{mode}-check.json", evidence)

    def test_decode_matches_teacher_prefill_and_stream(self, server):
        result = serve.decode_consistency(server[0], list(range(2, 130)))
        from vllm_cdna2.cli.bench import build_identity

        dispatch = read(server[0] / "dispatch.json")
        save(
            server[0] / "short.json",
            dict(
                result,
                diagnostic=False,
                unsplit=False,
                mode=dispatch["mode_requested"],
                device=dispatch["device_name"],
                **build_identity(),
            ),
        )
        assert not parity_check.scores(result)
        failures = [row for row in result["checks"] if not row["passed"]]
        assert result["stream_match"] and not failures, (result["stream_match"], failures)

    def test_batch_isolation(self, server):
        alpha, beta = isolation.seeds(serve.prompt_tokens)
        target, partner = isolation.inputs(alpha, beta, (65, 65))["AB"]
        for row in isolation.greedy_checks(serve.greedy_batch, target, partner):
            append(server[0] / "greedy-isolation.jsonl", row)
            assert len(row["expected"]["token_ids"]) == 16 and row["verdict"] == "pass", row
        for row in isolation.matrix(
            serve.teacher,
            alpha,
            beta,
            server[0],
            geometries=[(65, 65), (65, 1025), (1025, 65)],
            repetitions=1,
        ):
            append(server[0] / "teacher-isolation.jsonl", row)
            assert row["verdict"] == "pass", row

    def test_chunked_prefill_single_vs_batch(self, server):
        # Upstream ARM D prompt IDs and order. Compare the selected token
        # and its score over HTTP on the cache-off plugin serving path.
        from vllm_cdna2.models.inkling2_mini.chunk_probe import prompts as chunk_prompts

        prompts = chunk_prompts()
        singles = [serve.greedy_batch([prompt], max_tokens=1)[0] for prompt in prompts]
        batch = serve.greedy_batch(prompts, max_tokens=1)
        rows = [
            isolation.compare_continuations(f"chunked-{len(prompt)}", solo, batched)
            for prompt, solo, batched in zip(prompts, singles, batch, strict=True)
        ]
        save(server[0] / "chunked-prefill.json", rows)
        assert all(row["verdict"] == "pass" for row in rows), [
            (row["case"], row["position"], row["max_difference"]) for row in rows if row["verdict"] != "pass"
        ]

    def test_checkpoint_tokenizer_payload_framing(self, checkpoint):
        from transformers import AutoTokenizer
        from vllm.renderers.inkling import _HfBackedTmlTokenizer

        tokenizer = _HfBackedTmlTokenizer(
            AutoTokenizer.from_pretrained(checkpoint, local_files_only=True), split_special_tokens=True
        )
        end = tokenizer.encode_special("<|end_message|>")
        assert end == 200010 and end not in tokenizer.encode_text("<|end_message|>")

    def test_application_prompts(self, server, pytestconfig):
        out, info = server
        failures, suite = [], []
        for group in ("screening", "confirmation"):
            for row in serve.application(group, diagnostics=out):
                suite.append(row)
                append(out / "effort-low.jsonl", row)
                if row["verdict"] != "pass":
                    failures.append(row["case"])
                if (
                    pytestconfig.getoption("--probe-context-limit")
                    and row["case"] == "screening-6"
                    and row["finish_reason"] == "length"
                ):
                    retry = recall.context_limit(row, info["model_config"]["max_model_len"])
                    append(out / "accuracy.jsonl", retry)
        assert not failures, failures
        assert recall.check_suite(suite)


class TestMiniPrefixCache(PrefixControls):
    cached = True
