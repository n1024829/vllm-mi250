import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from vllm_cdna2 import isolation, serve
from vllm_cdna2.cli.report import compare, evidence_gap, paired, request_metrics
from vllm_cdna2.io import read, save


class MiniTests(unittest.TestCase):
    def test_matrix_fixed_slots_mixed_and_boundary_geometry(self):
        calls = []

        def teacher(prompts):
            calls.append([len(p) for p in prompts])
            return [[-x for x in ids[1:]] for ids in prompts]

        with tempfile.TemporaryDirectory() as temp:
            results = list(isolation.matrix(teacher, [1, 2], [3, 4], Path(temp)))
            self.assertEqual(len(calls), 16 * 3 * 6)
            self.assertEqual(len(results), len(calls))
            self.assertTrue(all(row["verdict"] == "pass" for row in results))
            self.assertEqual({r["state"] for r in results}, {"cold-engine", "warm-engine"})
            self.assertIn([65, 2048], calls)
            self.assertIn([2048, 65], calls)
            self.assertTrue(all([n, n] in calls for n in isolation.LENGTHS))

    def test_first_contamination_at_strict_limit_and_replay(self):
        def leak(batch):
            result = [[0.0] * (len(ids) - 1) for ids in batch]
            if len(batch) == 2 and batch[0][0] != batch[1][0]:
                result[0][1:3] = [-0.10, -0.3]
            return result

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (row,) = isolation.matrix(leak, [1], [2], root)
            self.assertEqual((row["stage"], row["position"]), ("isolation", 2))
            path = root / "first-failure.json"
            self.assertEqual(isolation.replay(path, leak)["position"], 2)
            list(isolation.matrix(leak, [3], [4], root))
            self.assertEqual(read(path)["alpha"], [1])

    def test_geometry_is_separate_from_partner_dependence(self):
        def teacher(batch):
            return [[-len(batch)] * (len(ids) - 1) for ids in batch]

        with tempfile.TemporaryDirectory() as temp:
            result = list(isolation.matrix(teacher, [1], [2], Path(temp)))
            self.assertEqual(result[-1]["stage"], "geometry")
            self.assertEqual([r["verdict"] for r in result[:4]], ["pass"] * 4)

    def test_teacher_requires_complete_exact_targets(self):
        choice = {"index": 0, "prompt_token_ids": [1, 2, 3], "prompt_logprobs": [None, None, None]}
        with patch("vllm_cdna2.serve.call", return_value={"choices": [choice]}):
            for query in ([[3, 2, 1]], [[1, 2, 3]]):
                with self.assertRaises(ValueError):
                    serve.teacher(query)
        with patch("vllm_cdna2.serve.call", return_value={"choices": []}), self.assertRaises(ValueError):
            serve.teacher([[1, 2]])

    def test_greedy_batch_detects_changed_answer_in_either_slot(self):
        target, partner = [11] * 65, [22] * 65
        for bad_slot in (0, 1):

            def generate(batch):
                outputs = [
                    {"prompt_token_ids": ids, "token_ids": [31, 32], "logprobs": [-0.2, -0.3]}
                    for ids in batch
                ]
                if len(batch) == 2 and batch[bad_slot] == target:
                    outputs[bad_slot]["token_ids"][1] = 33
                return outputs

            rows = list(isolation.greedy_checks(generate, target, partner))
            self.assertEqual([r["case"] for r in rows], ["A-vs-AB", "A-vs-BA"])
            self.assertEqual([r["position"] for r in rows], [2, None] if bad_slot == 0 else [None, 2])
            self.assertEqual(rows[bad_slot]["verdict"], "failed")

    def test_greedy_order_uses_two_fresh_sessions_and_replays_failure(self):
        target, partner = [3] * 65, [4] * 65

        def session(history, drift):
            def generate(batch):
                # Only a completed, unrelated single request changes the answer.
                changed = history == [[partner]] and batch == [target]
                history.append(batch)
                return [
                    {
                        "prompt_token_ids": ids,
                        "token_ids": [7, 8],
                        "logprobs": [0.0, -drift if changed else 0.0],
                    }
                    for ids in batch
                ]

            return generate

        first, second = [], []
        baseline = list(isolation.greedy_checks(session(first, 0.1), target, partner))
        reference = baseline[0]["expected"]
        setup = dict(target=target, partner=partner, first_request=reference)
        self.assertEqual(first, [[target], [target, partner], [partner, target]])
        self.assertTrue(all(r["verdict"] == "pass" for r in baseline))
        self.assertTrue(
            all(r["verdict"] == "pass" for r in isolation.greedy_checks(session([], 0.09), **setup))
        )
        failure = next(isolation.greedy_checks(session(second, 0.1), **setup))
        self.assertEqual(second, [[partner], [target]])
        self.assertEqual(
            (failure["case"], failure["verdict"], failure["position"]), ("A-first-vs-after-B", "failed", 2)
        )
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "first-failure.json"
            save(path, {"schema_version": 2, "greedy_setup": setup, "failure": failure})
            self.assertEqual(isolation.replay(path, None, session([], 0.1)), failure)
            self.assertIsNone(isolation.replay(path, None, session([], 0.0)))

    def test_greedy_http_checks_completed_outputs_and_restores_response_order(self):
        n = isolation.GREEDY_TOKENS

        def choice(i):
            return {
                "index": i,
                "prompt_token_ids": [i],
                "token_ids": [i + 4] * n,
                "finish_reason": "length",
                "logprobs": {"token_logprobs": [-0.25] * n},
            }

        with patch("vllm_cdna2.serve.call", return_value={"choices": [choice(1), choice(0)]}) as http:
            observed = serve.greedy_batch([[0], [1]])
        self.assertEqual([item["token_ids"][0] for item in observed], [4, 5])
        payload = http.call_args.args[1]
        self.assertEqual((payload["temperature"], payload["stream"], payload["max_tokens"]), (0, False, n))
        for bad in (
            {"finish_reason": "stop"},
            {"token_ids": [4]},
            {"prompt_token_ids": [99]},
            {"logprobs": {"token_logprobs": [None] * n}},
            {"index": 1},
        ):
            with patch("vllm_cdna2.serve.call", return_value={"choices": [dict(choice(0), **bad)]}):
                with self.assertRaises(ValueError):
                    serve.greedy_batch([[0]])

    def test_serving_gate_stops_before_matrix_on_second_request_token_flip(self):
        target, partner = [1] * 65, [2] * 65
        reference = {"prompt_token_ids": target, "token_ids": [5, 6], "logprobs": [-0.2, -0.3]}

        def generate(batch):
            return [dict(reference, prompt_token_ids=ids, token_ids=[5, 7]) for ids in batch]

        server = Mock(pid=42)
        server.poll.side_effect = [None, 0]
        with (
            tempfile.TemporaryDirectory() as temp,
            patch("vllm_cdna2.serve.subprocess.Popen", return_value=server),
            patch("vllm_cdna2.serve.call") as http,
            patch("vllm_cdna2.serve.greedy_batch", side_effect=generate) as gen,
            patch("vllm_cdna2.serve.matrix") as matrix,
            patch("vllm_cdna2.serve.prompt_tokens", side_effect=[[9], [1], [2]]),
            patch("vllm_cdna2.serve.read"),
            patch("vllm_cdna2.serve.expert_formats"),
            patch("vllm_cdna2.serve.worker_evidence", return_value=[]),
            patch("vllm_cdna2.runtime.check_version"),
        ):
            out = Path(temp)
            result = serve.run_engine({"runtime": "plugin", "tp": 1}, out, False, 1, reference)
            self.assertEqual([call.args[0] for call in gen.call_args_list], [[partner], [target]])
            self.assertEqual(http.call_args.args, ("/health",))
            matrix.assert_not_called()
            self.assertTrue(result["isolation_failed"])
            witness = read(out / "first-failure.json")
            self.assertEqual(witness["failure"]["position"], 2)
            self.assertEqual(witness["greedy_setup"]["first_request"], reference)

    def test_sse_counts_ids_not_chunks_and_checks_usage(self):
        def run(count=3, done=True, reason="length", single=False):
            chunks = [
                {
                    "choices": [
                        {"index": 0, "prompt_token_ids": [7, 8], "token_ids": [1, 2, 3] if single else [1, 2]}
                    ]
                },
                {"choices": [{"index": 0, "token_ids": [] if single else [3], "finish_reason": reason}]},
                {"choices": [], "usage": {"completion_tokens": count, "prompt_tokens": 2}},
            ]
            stream = "".join("data: " + json.dumps(c) + "\n\n" for c in chunks)
            if done:
                stream += "data: [DONE]\n"
            with (
                patch("urllib.request.urlopen", return_value=io.BytesIO(stream.encode())),
                patch("time.perf_counter", side_effect=[10, 11, 13, 14]),
            ):
                return serve.stream_request([7, 8], 3, "p")

        row = run()
        self.assertEqual(
            (row["status"], row["output_tokens"], row["ttft_s"], row["tpot_s"]), ("pass", 3, 1, 1)
        )
        self.assertIsNone(run(single=True)["tpot_s"])
        for bad in (run(count=2), run(done=False), run(reason="stop")):
            self.assertEqual(bad["status"], "failed")
        self.assertIsNone(request_metrics([dict(run(count=2), block=0, concurrency=1)])[0]["aggregate_tps"])

    def test_in_process_path_matches_exact_ids(self):
        engine = Mock()
        record = NS(prompt_token_ids=[1, 2], prompt_logprobs=[None, {2: NS(logprob=-0.25)}])
        engine.generate.return_value = [record]
        self.assertEqual(isolation.in_process_teacher(engine, None, [[1, 2]]), [[-0.25]])
        with self.assertRaises(ValueError):
            isolation.in_process_teacher(engine, None, [[2, 1]])

    def test_graph_only_uses_runtime_full_stats(self):
        log = "Capturing graph 1\n| 1 | 1 | 0 | PIECEWISE | 3 |\n| 1 | 2 | 0 | FULL | 7 |"
        self.assertEqual(serve.graph_counts(log), {})
        self.assertEqual(serve.graph_counts(log + "\n| 2 | 2 | 0 | CUDAGraphMode.FULL | 12 |"), {"2": 12})
        jobs = read(Path(__file__).parents[1] / "helpers/mini-cases.json")
        eager, graph, cached = [
            job for job in jobs if job["kind"] == "mini" and not job.get("slot_diagnostic")
        ]
        self.assertIn("--enable-prefix-caching", serve.serve_command(cached))
        self.assertIn("--no-enable-prefix-caching", serve.serve_command(eager))
        baseline = {"trial": eager, "requests": [], "verdict": "pass"}
        entry = dict(baseline, trial=graph)
        self.assertIn("graph replay", compare(entry, baseline, False)["reason"])
        self.assertIn("fresh engine", evidence_gap(baseline))
        missing = dict(
            baseline,
            dispatch={
                "engines": [
                    {"engine": i, "server_pid": i, "prefix_cache": False, "mode_requested": "eager"}
                    for i in range(2)
                ]
            },
        )
        self.assertIn("rank", evidence_gap(missing))
        for key, value in (
            ("gpu_ids", [1]),
            ("revision", "other"),
            ("prefix_cache", True),
            ("version", "0.34"),
        ):
            bad = dict(entry, trial=dict(graph, **{key: value}))
            self.assertEqual(compare(bad, baseline, False)["reason"], f"unmatched {key}")

    def test_fresh_engines_and_fail_fast(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            reference = {"prompt_token_ids": [1], "token_ids": [2], "logprobs": [-0.25]}

            def engine(trial, output, profile, index, first_request):
                self.assertEqual(first_request, reference if index else None)
                save(output / "dispatch.json", {"graph_replay_verified": False})
                return {"verdict": "provisional", "first_request": reference}

            with patch("vllm_cdna2.serve.run_engine", side_effect=engine) as invoke:
                self.assertEqual(serve.mini({}, path)["fresh_starts"], 2)
                self.assertEqual(invoke.call_count, 2)
            with patch("vllm_cdna2.serve.run_engine", return_value={"verdict": "failed"}) as invoke:
                self.assertEqual(serve.mini({}, path)["verdict"], "failed")
                self.assertEqual(invoke.call_count, 1)

    def test_paired_rejects_different_tokens_duplicate_blocks_and_dropped_requests(self):
        row = {
            "block": 0,
            "prompt_id": "p",
            "input_tokens": 1024,
            "output_tokens": 128,
            "prompt_token_ids": [1],
            "status": "pass",
            "concurrency": 1,
            "tpot_s": 0.2,
            "ttft_s": 0.1,
        }
        for bad in ([dict(row, prompt_token_ids=[2])], [row, row], [row, dict(row, block=1)]):
            self.assertEqual(paired([row], bad)["pairs"], 0)
        self.assertEqual(paired([row, dict(row, engine=1)], [row, dict(row, engine=1)])["pairs"], 2)

    def test_application_requires_stop_and_exact_json(self):
        case = {"screening": [{"prompt": "JSON", "json": {"x": 1}}]}
        for text, finish, verdict in [
            ('{"x": 1}', "stop", "pass"),
            ('{"x": 1}', "length", "failed"),
            ('<think>{"x": 1}', "stop", "failed"),
        ]:
            answer = {"choices": [{"message": {"content": text}, "finish_reason": finish}]}
            with (
                patch("vllm_cdna2.serve.read", return_value=case),
                patch("vllm_cdna2.serve.call", return_value=answer),
            ):
                self.assertEqual(serve.application()[0]["verdict"], verdict)
