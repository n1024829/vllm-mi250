import datetime as dt
import json
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cdna2 import campaign, oracle, serve, telemetry, trace
from cdna2.cli import simulation_config
from cdna2.io import read, save
from cdna2.models import ROOT
from cdna2.plan import checked_config, make_queue
from cdna2.report import verify_export


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)

    def test_trace_overlap_and_device_sampling(self):
        self.assertFalse(trace.summarize(self.path)["kernel_ns"])
        (self.path / "test_kernel_trace.csv").write_text(
            "Kernel_Name,Start_Timestamp,End_Timestamp\nattn,0,10\n_grouped_mm,5,13\nrccl,15,18\n")
        summary = trace.summarize(self.path)
        self.assertEqual(summary["kernel_ns"], {"attention": 10, "experts": 8, "collective": 3})
        self.assertEqual((summary["overlap_ns"], summary["uncovered_ns"]), (5, 2))
        device = {"bus": "a", "used_bytes": 10}
        samples = [{"hbm_devices": [device], "cpu_ticks": 50, "idle_ticks": 10},
                   {"hbm_devices": [dict(device, used_bytes=8)], "cpu_ticks": 60, "idle_ticks": 12}]
        row, = telemetry.summarize(samples)
        self.assertEqual((row["sampled_peak_bytes"], row["last_bytes"], row["host_cpu_percent"]), (10, 8, 80))

    def test_template_requires_budget_host_deadline_and_auto_stop(self):
        template = read(ROOT / "configs/rental.example.json")
        valid = dict(template, gpu_ids=[0], host=socket.gethostname(), provider_auto_stop=True,
                     storage_cap_bytes=1 << 30, transfer_cap_bytes=1 << 27, export_directory=str(self.path),
                     stop_utc=(dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=2)).isoformat())
        with patch("cdna2.plan.shutil.which", return_value="docker"):
            self.assertEqual(checked_config(valid)["scope"], "first")
            for key in ("gpu_ids", "host", "provider_auto_stop", "storage_cap_bytes", "transfer_cap_bytes",
                        "stop_utc", "export_directory"):
                with self.assertRaises(ValueError):
                    checked_config(dict(valid, **{key: template[key]}))

    def test_cumulative_export_budget_and_storage(self):
        run = self.path / "delivery"
        cfg = simulation_config(1, 120, 2, run)
        campaign.initialise(run, cfg, True)
        cfg.update(export_directory=str(self.path / "mount"), transfer_cap_bytes=10000000)
        manifest = dict(read(run / "manifest.json"), simulated=False, config=cfg)
        self.assertFalse(campaign.storage_available(run, {"storage_cap_bytes": 1}))
        target = campaign.deliver(run, manifest, final=True)
        self.assertGreater(verify_export(target), 1)
        cfg["transfer_cap_bytes"] = target.stat().st_size + 200
        with self.assertRaisesRegex(ValueError, "transfer cap"):
            campaign.deliver(run, manifest, final=True)
        self.assertGreater(verify_export(target), 1)

    def test_two_devices_require_collective_evidence_before_tp2(self):
        jobs = make_queue({"gpu_ids": [0, 1], "enable_tp2": True})
        self.assertEqual(len([j for j in jobs if j["kind"] == "collective"]), 1)
        self.assertFalse(any(t["kind"] == "collective" for t in make_queue({"gpu_ids": [0]})))
        tp2 = next(j for j in jobs if j.get("tp") == 2)
        with patch("cdna2.campaign.rows", return_value=jobs), patch("cdna2.campaign.completed",
                   side_effect=[(self.path, {"verdict": "pass"}), (self.path, {"verdict": "failed"})]):
            self.assertIn("RCCL", campaign.available(tp2, {}, False, self.path)[1])

    def test_streamed_independent_logits_and_high_margin_regression(self):
        origin = dict(oracle.recipe(), schema_version=1, independent=True, implementation="publisher-reference",
                      source_sha256="1" * 64, cases=[{"id": "tiny", "token_ids": [0, 1]}])
        logits = self.path / "tiny.jsonl"
        reference = self.path / "scores.json"
        with patch("cdna2.oracle.vocab_size", return_value=3):
            logits.write_text(json.dumps({"id": "tiny", "position": 1, "prefix": [0], "logits": [3, 0, 1]}))
            data = oracle.build(origin, logits)
        save(reference, data)
        case, = data["cases"]
        with patch("cdna2.serve.teacher", return_value=[(case["target_logprobs"], case["top"])]):
            self.assertEqual(serve.compare_oracle(reference, origin["revision"])[0]["verdict"], "pass")
        case["greedy_token_ids"] = [2, 0, 1]
        save(reference, data)
        with patch("cdna2.serve.teacher", return_value=[(case["target_logprobs"], case["top"])]), \
                patch("cdna2.serve.call", return_value={"choices": [{"prompt_token_ids": [0, 1],
                                                                      "token_ids": [2, 1, 1]}]}):
            greedy = serve.compare_oracle(reference, origin["revision"])[1]
            self.assertEqual((greedy["verdict"], greedy["position"]), ("failed", 2))
        del case["greedy_token_ids"]
        save(reference, data)
        top = [[(2, -.1), (0, -2)]]
        with patch("cdna2.serve.teacher", return_value=[(case["target_logprobs"], top)]):
            self.assertEqual(serve.compare_oracle(reference, origin["revision"])[0]["verdict"], "failed")
