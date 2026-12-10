import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from types import SimpleNamespace as NS

from cdna2 import isolation, serve
from cdna2.io import read, save
from cdna2.plan import make_queue
from cdna2.report import compare, evidence_gap, paired, request_metrics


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
            result = [[0.] * (len(ids) - 1) for ids in batch]
            if len(batch) == 2 and batch[0][0] != batch[1][0]:
                result[0][1:3] = [-.10, -.3]
            return result
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            row, = isolation.matrix(leak, [1], [2], root)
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
        with patch("cdna2.serve.call", return_value={"choices": [choice]}):
            for query in ([[3, 2, 1]], [[1, 2, 3]]):
                with self.assertRaises(ValueError):
                    serve.teacher(query)
        with patch("cdna2.serve.call", return_value={"choices": []}), self.assertRaises(ValueError):
            serve.teacher([[1, 2]])

    def test_sse_counts_ids_not_chunks_and_checks_usage(self):
        def run(count=3, done=True, reason="length", single=False):
            chunks = [{"choices": [{"index": 0, "prompt_token_ids": [7, 8],
                                    "token_ids": [1, 2, 3] if single else [1, 2]}]},
                      {"choices": [{"index": 0, "token_ids": [] if single else [3], "finish_reason": reason}]},
                      {"choices": [], "usage": {"completion_tokens": count, "prompt_tokens": 2}}]
            stream = "".join("data: " + json.dumps(c) + "\n\n" for c in chunks)
            if done:
                stream += "data: [DONE]\n"
            with patch("urllib.request.urlopen", return_value=io.BytesIO(stream.encode())), \
                    patch("time.perf_counter", side_effect=[10, 11, 13, 14]):
                return serve.stream_request([7, 8], 3, "p")
        row = run()
        self.assertEqual((row["status"], row["output_tokens"], row["ttft_s"], row["tpot_s"]), ("pass", 3, 1, 1))
        self.assertIsNone(run(single=True)["tpot_s"])
        for bad in (run(count=2), run(done=False), run(reason="stop")):
            self.assertEqual(bad["status"], "failed")
        self.assertIsNone(request_metrics([dict(run(count=2), block=0, concurrency=1)])[0]["aggregate_tps"])

    def test_in_process_path_matches_exact_ids(self):
        engine = Mock()
        record = NS(prompt_token_ids=[1, 2], prompt_logprobs=[None, {2: NS(logprob=-.25)}])
        engine.generate.return_value = [record]
        self.assertEqual(isolation.in_process_teacher(engine, None, [[1, 2]]), [[-.25]])
        with self.assertRaises(ValueError):
            isolation.in_process_teacher(engine, None, [[2, 1]])

    def test_graph_only_uses_runtime_full_stats(self):
        log = "Capturing graph 1\n| 1 | 1 | 0 | PIECEWISE | 3 |\n| 1 | 2 | 0 | FULL | 7 |"
        self.assertEqual(serve.graph_counts(log), {})
        self.assertEqual(serve.graph_counts(log + "\n| 2 | 2 | 0 | CUDAGraphMode.FULL | 12 |"), {"2": 12})
        jobs = make_queue({"gpu_ids": [0]})
        eager, graph, cached = [job for job in jobs if job["kind"] == "mini" and not job.get("slot_diagnostic")]
        self.assertIn("--enable-prefix-caching", serve.serve_command(cached))
        self.assertIn("--no-enable-prefix-caching", serve.serve_command(eager))
        baseline = {"trial": eager, "requests": [], "verdict": "pass"}
        entry = dict(baseline, trial=graph)
        self.assertIn("graph replay", compare(entry, baseline, False)["reason"])
        self.assertIn("fresh engine", evidence_gap(baseline))
        missing = dict(baseline, dispatch={"engines": [
            {"engine": i, "server_pid": i, "prefix_cache": False, "mode_requested": "eager"} for i in range(2)]})
        self.assertIn("rank", evidence_gap(missing))
        for key, value in (("gpu_ids", [1]), ("revision", "other"), ("prefix_cache", True), ("version", "0.34")):
            bad = dict(entry, trial=dict(graph, **{key: value}))
            self.assertEqual(compare(bad, baseline, False)["reason"], f"unmatched {key}")

    def test_fresh_engines_and_fail_fast(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            def engine(trial, output, profile, index):
                save(output / "dispatch.json", {"graph_replay_verified": False})
                return {"verdict": "provisional"}
            with patch("cdna2.serve.run_engine", side_effect=engine) as invoke:
                self.assertEqual(serve.mini({}, path)["fresh_starts"], 2)
                self.assertEqual(invoke.call_count, 2)
            with patch("cdna2.serve.run_engine", return_value={"verdict": "failed"}) as invoke:
                self.assertEqual(serve.mini({}, path)["verdict"], "failed")
                self.assertEqual(invoke.call_count, 1)

    def test_paired_rejects_different_tokens_duplicate_blocks_and_dropped_requests(self):
        row = {"block": 0, "prompt_id": "p", "input_tokens": 1024, "output_tokens": 128,
               "prompt_token_ids": [1], "status": "pass", "concurrency": 1, "tpot_s": .2, "ttft_s": .1}
        for bad in ([dict(row, prompt_token_ids=[2])], [row, row], [row, dict(row, block=1)]):
            self.assertEqual(paired([row], bad)["pairs"], 0)
        self.assertEqual(paired([row, dict(row, engine=1)], [row, dict(row, engine=1)])["pairs"], 2)

    def test_application_requires_stop_and_exact_json(self):
        case = {"screening": [{"prompt": "JSON", "json": {"x": 1}}]}
        for text, finish, verdict in [('{"x": 1}', "stop", "pass"), ('{"x": 1}', "length", "failed"),
                                      ('<think>{"x": 1}', "stop", "failed")]:
            answer = {"choices": [{"message": {"content": text}, "finish_reason": finish}]}
            with patch("cdna2.serve.read", return_value=case), patch("cdna2.serve.call", return_value=answer):
                self.assertEqual(serve.application()[0]["verdict"], verdict)
