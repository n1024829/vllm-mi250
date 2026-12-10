import subprocess
import sys
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from cdna2 import campaign, cli
from cdna2.io import read, rows, save
from cdna2.models import ROOT
from cdna2.plan import make_queue
from cdna2.report import analyse, export, verify_export


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir = Path(tmp.name) / "sim"
        self.cfg = cli.simulation_config(1, 120, 2, self.run_dir)

    def plan_subset(self, names):
        jobs = [j for j in make_queue(self.cfg, True, True) if j["candidate"] in names]
        with patch("cdna2.campaign.make_queue", return_value=jobs):
            campaign.initialise(self.run_dir, self.cfg, True)
        return jobs

    def test_deadline_includes_cleanup_and_recheck_after_preflight(self):
        manifest = {"working_deadline": 1000, "simulated": False, "config": {}}
        job = {"id": "sample", "timeout": 90}
        self.assertTrue(campaign.fits(manifest, job, 880))
        self.assertFalse(campaign.fits(manifest, job, 880.01))
        with patch("cdna2.campaign.available", return_value=None), patch("cdna2.campaign.docker_args", return_value=[]), \
                patch("cdna2.campaign.time.time", side_effect=[880, 881]), patch("subprocess.Popen") as launch:
            outcome = campaign.run_attempt(self.run_dir, manifest, job, self.run_dir / "1", "name", "label")
            self.assertEqual(outcome["verdict"], "budget")
            launch.assert_not_called()

    def test_stalled_worker_interruption_duplicate_submission_and_recovery(self):
        run = self.run_dir
        first, stall = self.plan_subset(["baseline", "stall"])
        proc = subprocess.Popen([getattr(sys, "_base_executable", sys.executable), "-m", "cdna2", "run", "--run-dir", str(run)],
                                cwd=ROOT, stdout=subprocess.DEVNULL)
        try:
            deadline = time.monotonic() + 12
            while time.monotonic() < deadline:
                if (run / "active.json").exists() and read(run / "active.json")["trial"] == stall["id"]:
                    break
                time.sleep(.02)
            previous, result = campaign.completed(run, first)
            self.assertEqual(result["verdict"], "pass")
            self.assertEqual(read(run / "active.json")["trial"], stall["id"])
            with self.assertRaisesRegex(ValueError, "Already active"):
                cli.launch(run)
        finally:
            proc.kill()
            proc.wait(timeout=10)
        campaign.run_campaign(run)
        self.assertEqual(campaign.completed(run, first)[0], previous)
        self.assertEqual(previous.name, "1", rows(run / "events.jsonl"))
        self.assertEqual(campaign.completed(run, stall)[1]["verdict"], "timeout")
        self.assertEqual(len(campaign.attempts(run, stall)), 2)
        self.assertIn("interrupted", [e["event"] for e in rows(run / "events.jsonl")])
        self.assertFalse((run / "active.json").exists())

    def test_export_failure_then_resume_does_not_relaunch(self):
        run = self.run_dir
        self.cfg["export_directory"] = str(run.parent / "store")
        trial, = self.plan_subset(["baseline"])
        with patch("cdna2.report.export", side_effect=OSError("mount unavailable")), self.assertRaises(OSError):
            campaign.run_campaign(run)
        self.assertFalse(cli.status(run)["finished"])
        self.assertTrue(cli.status(run)["export_failed"])
        campaign.run_campaign(run)
        self.assertEqual(len(campaign.attempts(run, trial)), 1)
        self.assertTrue(cli.status(run)["finished"])
        self.assertFalse(cli.status(run)["export_failed"])
        self.assertGreater(verify_export(run.parent / "store/sim/latest.zip"), 5)

    def test_archive_redacts_raw_records_rebuilds_and_detects_corruption(self):
        run = self.run_dir
        self.cfg.update(mini_checkpoint="/private/mini", host="secret-machine", password="never-show-this")
        trial, = self.plan_subset(["baseline"])
        campaign.run_campaign(run)
        attempt = campaign.completed(run, trial)[0]
        (run / "rental.private.json").write_text("never-show-this")
        (attempt / "weights.bin").write_bytes(b"weight")
        (run / "run.log").write_text("HF_TOKEN=credential Authorization: Bearer access-text /private/mini")
        archive = export(run, run.parent / "clean.zip")
        with zipfile.ZipFile(archive) as z:
            self.assertNotIn("rental.private.json", z.namelist())
            self.assertFalse(any(name.endswith(".bin") for name in z.namelist()))
            body = b"".join(z.read(name) for name in z.namelist())
            for sentinel in (b"credential", b"access-text", b"never-show-this", b"/private/mini", b"secret-machine"):
                self.assertNotIn(sentinel, body)
            restored = run.parent / "restored"
            z.extractall(restored)
        self.assertIsNotNone(campaign.completed(restored, trial))
        before = (restored / "report/summary.md").read_bytes()
        self.assertEqual(analyse(restored).read_bytes(), before)
        archive.write_bytes(archive.read_bytes() + b"corrupt")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            verify_export(archive)

    def test_missing_or_corrupted_evidence_invalidates_success(self):
        run = self.run_dir
        job, = self.plan_subset(["baseline"])
        campaign.run_campaign(run)
        directory = campaign.completed(run, job)[0]
        (directory / "accuracy.jsonl").write_text("corrupt")
        self.assertIsNone(campaign.completed(run, job))
        with self.assertRaisesRegex(ValueError, "Changed raw"):
            export(run, run.parent / "bad.zip")
        (directory / "accuracy.jsonl").unlink()
        with self.assertRaisesRegex(ValueError, "Changed raw"):
            export(run, run.parent / "missing.zip")
        save(directory / "status.json", {"verdict": "pass", "hashes": {}})
        self.assertIsNone(campaign.completed(run, job))

    def test_invalid_active_owner_and_stale_lock(self):
        run = self.run_dir
        trial, = self.plan_subset(["baseline"])
        manifest = read(run / "manifest.json")
        with self.assertRaisesRegex(ValueError, "Foreign"):
            campaign.reconcile(run, manifest, {"owner": "foreign", "trial": trial["id"], "attempt": 1})
        (run / "supervisor.lock").write_text("stale")
        with campaign.lock(run / "supervisor.lock"):
            with self.assertRaises(ValueError):
                cli.launch(run)

    def test_first_scope_and_oom_reduction_are_isolated(self):
        jobs = make_queue(dict(self.cfg, scope="first", sample_directory="/samples"))
        self.assertEqual(len([j for j in jobs if j["kind"] == "prefix"]), 5)
        primary = [j for j in jobs if j["kind"] == "mini" and "after_oom" not in j and not j.get("slot_diagnostic")]
        self.assertEqual(len(primary), 1)
        self.assertTrue(any(j.get("slot_diagnostic") and j.get("when") == "mini_isolation_failed" for j in jobs))
        self.assertEqual(primary[0]["mode"], "eager")
        reduced = next(j for j in jobs if j.get("after_oom") == primary[0]["order"])
        self.assertIsNone(reduced["pair"])
        self.assertNotEqual(primary[0]["id"], reduced["id"])
        self.assertLess(reduced["input_tokens"], primary[0]["input_tokens"])
        self.assertEqual(len(jobs), len({j["id"] for j in jobs}))

    def test_optional_bad_pack_does_not_abort_synthetic_queue(self):
        self.cfg["sample_directory"] = str(self.run_dir.parent / "absent")
        self.plan_subset(["baseline"])
        self.assertEqual(read(self.run_dir / "sample-blocked.json")["verdict"], "blocked")
        campaign.run_campaign(self.run_dir)
        self.assertTrue(cli.status(self.run_dir)["finished"])
