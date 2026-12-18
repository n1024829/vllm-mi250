import io
import math
import subprocess
import sys
import tempfile
import time
import unittest
import zipfile
from pathlib import Path

from cdna2 import campaign, reference
from cdna2.cli import simulation_config, status
from cdna2.io import read, rows, save
from cdna2.models import MINI, ROOT, checkpoint_check, model_shape, models
from cdna2.plan import checked_config, make_queue
from cdna2.report import analyse, export, paired
from cdna2.samples import Budget, read_range
from cdna2.serve import forced_logprobs


class RangeResponse(io.BytesIO):
    def __init__(self, status, headers, content=b"data"):
        super().__init__(content)
        self.status = status
        self.headers = headers
        self.body_requested = False

    def read(self, count=-1):
        self.body_requested = True
        return super().read(count)


class ReferenceTests(unittest.TestCase):
    def test_fp4_values_and_exact_odd_packing(self):
        self.assertEqual([reference.e2m1(i) for i in range(16)],
                         [0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.])
        self.assertEqual(math.copysign(1, reference.e2m1(8)), -1)
        self.assertEqual(reference.unpack(reference.pack(list(range(15))), 15), list(range(15)))
        self.assertEqual(reference.pack([1, 2, 3]), b"\x21\x03")

    def test_fp8_boundaries(self):
        self.assertEqual(reference.e4m3fn(1), 2 ** -9)
        self.assertEqual(reference.e4m3fn(0x38), 1)
        self.assertEqual(reference.e4m3fn(0x7e), 448)
        self.assertTrue(math.isnan(reference.e4m3fn(0xff)))
        self.assertEqual(reference.e8m0(0), 2 ** -127)
        self.assertEqual(reference.e8m0(127), 1)
        self.assertTrue(math.isnan(reference.e8m0(255)))

    def test_block_layouts_and_matmul(self):
        self.assertEqual(reference.decode(bytes([0x23]), bytes([0x38]), n=1, k=2,
                                          fmt="nvfp4", outer=2), [[3., 2.]])
        result = reference.decode(bytes([0x38] * 99), bytes([127, 128, 129, 130]),
                                  n=3, k=33, fmt="mxfp8", row_block=2)
        self.assertEqual([row[-1] for row in result], [2, 2, 8])
        self.assertEqual(reference.matmul([[2, 3]], [[1, 2]]), [[8]])
        self.assertEqual(reference.stable_topk([0, 1, 1, 1], 2), [1, 2])
        with self.assertRaises(ValueError):
            reference.decode(b"\x7f", b"\x7f", n=1, k=1, fmt="mxfp8")

    def test_pinned_prompt_logprob_shape(self):
        self.assertEqual(forced_logprobs({"prompt_token_ids": [1, 2],
            "prompt_logprobs": [None, {"2": {"logprob": -0.2, "rank": 1}}]}), [-0.2])


class SampleTests(unittest.TestCase):
    def test_reject_full_shard_without_reading_body(self):
        http = RangeResponse(200, {"Content-Length": "1000000"})
        with self.assertRaisesRegex(ValueError, "exact byte"):
            read_range("https://example.org/shard", 0, 3, 1000000, Budget(8),
                       opener=lambda request, **kwargs: http)
        self.assertFalse(http.body_requested)

    def test_exact_range_and_cumulative_budget(self):
        def opener(request, **kwargs):
            self.assertEqual(request.headers["Range"], "bytes=2-5")
            return RangeResponse(206, {"Content-Range": "bytes 2-5/100"})
        budget = Budget(6)
        self.assertEqual(read_range("https://example.org/shard", 2, 5, 100, budget, opener), b"data")
        with self.assertRaisesRegex(ValueError, "budget"):
            read_range("https://example.org/shard", 2, 5, 100, budget, opener)
        bad_total = RangeResponse(206, {"Content-Range": "bytes 2-5/99"})
        with self.assertRaises(ValueError):
            read_range("https://example.org/shard", 2, 5, 100, Budget(8), lambda *a, **k: bad_total)
        self.assertFalse(bad_total.body_requested)

    def test_publisher_shapes_and_scope(self):
        known = models()
        self.assertEqual(set(known), {MINI, "thinkingmachines/Inkling-2-Small", "Amazon-FMR/Ergo",
                                      "mistralai/NemoChonk-Nano-95B-A7B-Preview",
                                      "mistralai/NemoChonk-Flash-422B-A24B-Preview"})
        self.assertEqual(model_shape(known[MINI])["loop_passes"], 3)
        self.assertEqual(model_shape(known["thinkingmachines/Inkling-2-Small"])["experts"], 384)
        self.assertEqual(model_shape(known["Amazon-FMR/Ergo"])["experts"], 256)
        cfg = simulation_config(2, 180, 3, Path("model-profiles"))
        queue = make_queue(cfg)
        self.assertTrue(any(trial["format"] == "mxfp4" for trial in queue))
        self.assertTrue(all("Mistral" not in trial["model"] for trial in queue))


class CampaignTests(unittest.TestCase):
    def test_exclusive_lock_recovers_after_exit(self):
        with tempfile.TemporaryDirectory() as temp:
            file = Path(temp) / "supervisor.lock"
            with campaign.lock(file):
                with self.assertRaises(ValueError), campaign.lock(file):
                    pass
            with campaign.lock(file):
                self.assertTrue(file.exists())

    def test_missing_model_and_invalid_config(self):
        with tempfile.TemporaryDirectory() as temp:
            self.assertIn("config.json", checkpoint_check(temp))
        cfg = simulation_config(1, 60, 3, Path("bad-config"))
        cfg["sample_cap_bytes"] = 1
        with self.assertRaises(ValueError):
            checked_config(cfg, True)

    def test_qualification_rehearsal_resume_and_export(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp) / "simulation"
            config = simulation_config(1, 120, 2, run)
            trials = campaign.initialise(run, config, simulated=True, rehearsal=True)
            previous = run / "trials" / trials[0]["id"] / "1"
            previous.mkdir(parents=True)
            (previous / ".partial-result").write_text('{"verdict": ', encoding="utf-8")
            campaign.run_campaign(run)
            result = status(run)
            for failure in ("failed", "oom", "crash", "timeout", "blocked", "unsupported"):
                self.assertIn(failure, result["counts"])
            self.assertTrue(result["finished"])
            candidates = (run / "report/comparisons.csv").read_text()
            self.assertIn("contamination,baseline", candidates)
            self.assertIn("faster,baseline", candidates)
            self.assertIn("Best simulated candidate is faster", analyse(run).read_text(encoding="utf-8"))
            first = campaign.completed(run, trials[0])[0]
            self.assertEqual(first.name, "2")
            self.assertIn("Only one selected GPU", campaign.completed(run, trials[-1])[1]["error"])
            self.assertEqual(campaign.completed(run, trials[-2])[0].name, "2")
            old = len(rows(run / "events.jsonl"))
            campaign.run_campaign(run)
            self.assertEqual(len(rows(run / "events.jsonl")), old)
            zip_path = export(run, Path(temp) / "report.zip")
            with zipfile.ZipFile(zip_path) as archive:
                self.assertIn("checksums.sha256", archive.namelist())
                self.assertNotIn("active.json", archive.namelist())
                self.assertFalse(any(Path(name).name.startswith(".partial") for name in archive.namelist()))

    def test_two_gpu_plan_and_elapsed_deadline(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp) / "budget"
            config = simulation_config(2, 30, 1, run)
            trials = campaign.initialise(run, config, simulated=True)
            self.assertEqual(trials[-1]["gpu_ids"], [0, 1])
            data = read(run / "manifest.json")
            data["working_deadline"] = 0
            save(run / "manifest.json", data)
            campaign.watchdog(run)
            campaign.run_campaign(run)
            self.assertEqual(status(run)["counts"], {"budget": len(trials)})
            self.assertTrue((run / "watchdog.json").is_file())

    def test_detached_supervisor_survives_submitter_exit(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp) / "detach"
            config = simulation_config(2, 60, 1, run)
            campaign.initialise(run, config, simulated=True)
            subprocess.run([sys.executable, "-m", "cdna2", "start", "--run-dir", str(run)],
                           cwd=ROOT, check=True, timeout=10, capture_output=True)
            deadline = time.monotonic() + 40
            while time.monotonic() < deadline:
                if (run / "watchdog.json").exists() and status(run)["finished"]:
                    break
                time.sleep(0.25)
            self.assertTrue(status(run)["finished"])
            self.assertTrue((run / "watchdog.json").exists())
            last = rows(run / "queue.jsonl")[-1]
            self.assertEqual(campaign.completed(run, last)[1]["verdict"], "pass")

    def test_pairing_requires_same_repetition_and_prompt(self):
        row = {"block": 0, "prompt_id": "p", "input_tokens": 1024, "output_tokens": 128,
               "status": "pass", "concurrency": 1, "tpot_s": 0.1, "ttft_s": 0.2}
        self.assertEqual(paired([row], [dict(row, prompt_id="q")]), {"pairs": 0})
        self.assertEqual(paired([row], [dict(row, tpot_s=0.05)])["ratio"], 2)


if __name__ == "__main__":
    unittest.main()
