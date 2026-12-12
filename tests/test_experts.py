import math
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from cdna2 import campaign, expert_fixture as fixture, expert_plan as plan, sample_checks
from cdna2.io import digest, read
from cdna2.models import DATA, model_shape, models
from cdna2.plan import make_queue
from cdna2.reference import decode
from cdna2.samples import MAX_SLICE, sample_plan

SMALL = "thinkingmachines/Inkling-2-Small"
ERGO = "Amazon-FMR/Ergo"


class PrefixTests(unittest.TestCase):
    def test_lock_covers_every_complete_row_and_real_support_tensors(self):
        gold = read(DATA / "probes.lock.json")
        self.assertEqual(len(gold), 6)
        self.assertEqual(sum(r["rows"] for r in gold.values()), 174)
        sources = read(DATA / "headers.lock.json")["sources"]
        self.assertCountEqual([(s["model"], s["format"], s["file"]) for s in sources],
                              [(j["model"], j["format"], j["file"]) for j in sample_plan()["jobs"]])
        for source in sources:
            metas = {t["tensor"]: t for t in source["tensors"]}
            for name, t in metas.items():
                if name + "_scale" not in metas:
                    continue
                scale = metas[name + "_scale"]
                probe = gold[source["model"] + "/" + name]
                self.assertEqual(probe["rows"], min(t["prefix_bytes"] // t["shape"][-1],
                                                    scale["prefix_bytes"] // scale["shape"][-1]))
                info = probe["support"]
                self.assertEqual(len(set(info["zero_input_topk"])), 8)
                if "Ergo" in source["model"]:
                    self.assertEqual((info["bias_entries"], info["router_rows"]), (256, 128))
                    self.assertEqual(len(set(info["sparse_input_topk"])), 8)
                    self.assertEqual(info["shared_up_proj"]["rows"], 4)
                    self.assertEqual(info["shared_down_proj"]["rows"], 4)
                    self.assertEqual(info["expert_output_norm.scale"]["rows"], 2)
                    self.assertEqual(info["shared_expert_output_norm.scale"]["rows"], 1)
                else:
                    self.assertEqual((info["bias_entries"], info["router_rows"]), (384, 7))
                    self.assertNotIn("sparse_input_topk", info)

    def test_bad_reference_and_incomplete_results_are_rejected(self):
        gold = read(DATA / "probes.lock.json")
        key = next(iter(gold))
        model, tensor = key.rsplit("/", 1)
        bad = dict(gold[key], model=model, tensor=tensor, dot_sha256="0" * 64)
        for records in ([], [bad]):
            with patch.object(sample_checks, "_observations", return_value=iter(records)):
                with self.assertRaisesRegex(ValueError, "scalar probe"):
                    list(sample_checks.prefixes("unused", 1))

    def test_bfloat16_support_and_nonfinite_rejection(self):
        self.assertEqual(sample_checks._values({"dtype": "BF16"}, bytes.fromhex("803f00c0")), [1., -2.])
        for dtype, data in (("BF16", bytes.fromhex("807f")), ("F32", struct.pack("<f", float("nan"))),
                            ("U8", b"x")):
            with self.assertRaises(ValueError):
                sample_checks._values({"dtype": dtype}, data)


class ExpertTests(unittest.TestCase):
    def test_both_projections_with_real_router_width_and_branch_precision(self):
        expected = {(SMALL, "nvfp4"): "2c090edb6f0a8f9aa59b81ff6d0292304f3df854cb3ebe8f703cf301d53fc5d1",
                    (SMALL, "mxfp8"): "57484376bae901f209c73f5f8a86ac407b97130c45b30b0ddadd7fe67b43e756",
                    (ERGO, "mxfp4"): "d16d8cc699f7b897aeec5a35c8a9267cdbed57163388d60b9e9b1e1248420008"}
        for model, fmt in expected:
            data = fixture.reference(model, fmt)
            self.assertEqual(len(data["combine"]), 128)
            self.assertEqual(len(data["down"]), 2 * 8 * 64)
            self.assertEqual(digest(data), expected[model, fmt])
        for fmt in ("nvfp4", "mxfp8"):
            with self.assertRaises(ValueError):
                fixture.reference(ERGO, fmt)

    def test_sparse_oracle_agrees_with_byte_decode_across_group_boundaries(self):
        x = fixture.inputs(1, 96)[0]
        for fmt, ergo in (("nvfp4", False), ("mxfp8", False), ("mxfp4", True)):
            for idx in (0, 127, 192, 383):
                w = decode(*fixture.layout(fmt, 128, 96, idx), n=128, k=96, fmt=fmt)
                self.assertEqual(fixture._project(x, w, fmt, ergo),
                                 fixture.sparse_project(x, 128, idx, fmt, ergo))

    def test_local_expert_remap_reuse_skew_and_cross_shard(self):
        for name in (SMALL, ERGO):
            shape = model_shape(models()[name])
            for pattern in fixture.PATTERNS:
                result = fixture.routing(name, 16, pattern)
                self.assertEqual(len(result["logits"][0]), shape["experts"])
                for ids, local in zip(result["ids"], result["local"], strict=True):
                    self.assertEqual(len(set(ids)), 8)
                    self.assertEqual([result["bank"][i] for i in local], ids)
                overlap = set.intersection(*(set(row) for row in result["ids"]))
                self.assertEqual(len(overlap), {"reuse": 8, "skew": 7, "spread": 0}[pattern])
                if pattern == "spread":
                    self.assertEqual(result["bank"][8], shape["experts"] // 2)
        with self.assertRaises(ValueError):
            list(fixture.schedules(shape, 1, "bogus"))

    def test_expert_jobs_are_independent_of_mini_and_use_the_correct_runtime(self):
        cfg = {"gpu_ids": [0]}
        self.assertFalse(any(t["kind"] == "experts" for t in make_queue(dict(cfg, scope="first"))))
        queue = make_queue(cfg)
        jobs = [t for t in queue if t["kind"] == "experts"]
        self.assertCountEqual([(j["model"], j["format"]) for j in jobs],
                              [(SMALL, "nvfp4"), (SMALL, "mxfp8"), (ERGO, "mxfp4")])
        for job in jobs:
            ergo = "Ergo" in job["model"]
            self.assertEqual(job["runtime"], "stock" if ergo else "plugin")
            self.assertEqual(job["scope"], "layer")
            self.assertEqual({case[1] for case in job["cases"]}, set(fixture.PATTERNS))
            for registered in (True, False):
                def result(run, trial):
                    good = trial["kind"] == "device" or (registered and trial["kind"] == "plugin")
                    return run, {"verdict": "pass" if good else "failed"}
                with patch("cdna2.campaign.rows", return_value=queue), patch("cdna2.campaign.completed", result):
                    reason = campaign.available(job, cfg, False, Path("."))
                    self.assertEqual(reason is None, ergo or registered)


class PlanTests(unittest.TestCase):
    def test_ranges_are_aligned_bounded_and_match_at_the_shard_boundary(self):
        record = plan.range_plan()
        self.assertEqual(record["bytes"], 15717400)
        self.assertEqual(len(record["ranges"]), 50)
        self.assertEqual(record["bytes"], sum(r["length"] for r in record["ranges"]))
        for item in record["ranges"]:
            self.assertLessEqual(item["length"], MAX_SLICE)
            self.assertLessEqual(item["offset"] + item["length"], item["total"])
        for model, src, _ in plan._profiles():
            width = model_shape(model)["experts"]
            ranges = [r for r in record["ranges"] if r["model"] == model["id"] and r["format"] == src["format"]]
            for t in src["tensors"]:
                entries = [r for r in ranges if r["tensor"] == t["tensor"]]
                self.assertTrue(entries)
                if len(t["shape"]) == 3:
                    self.assertEqual({r["expert"] for r in entries}, {width // 2 - 1, width // 2})
                    for row in entries:
                        self.assertEqual(row["offset"], t["offset"] + row["expert"] * (t["tensor_bytes"] // width))
                        self.assertEqual(row["length"], 64 * t["shape"][-1])

    def test_request_refused_before_transfer_and_partial_failure_has_no_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "new"
            reader = Mock(side_effect=OSError("disconnected"))
            with self.assertRaises(ValueError):
                plan.acquire(root, plan.range_plan()["bytes"] - 1, reader=reader)
            reader.assert_not_called()
            with self.assertRaises(OSError):
                plan.acquire(root, plan.MAX_PACK, reader=reader)
            self.assertTrue((root / "reservation.json").exists())
            self.assertFalse((root / "ranges.json").exists())
            with self.assertRaises(FileExistsError):
                plan.acquire(root, plan.MAX_PACK, reader=reader)

    def test_mock_acquisition_verifies_content_and_pinned_receipt(self):
        def reader(url, start, end, total, budget):
            self.assertTrue(url.startswith("https://huggingface.co/"))
            budget.reserve(end - start + 1)
            return bytes([start % 251]) * (end - start + 1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "test-pack"
            summary = plan.acquire(root, plan.MAX_PACK, reader=reader)
            self.assertEqual(summary["ranges"], 50)
            with self.assertRaisesRegex(ValueError, "receipt"):
                plan.verify(root, "b" * 64)
            next(root.glob("*.bin")).write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "payload"):
                plan.verify(root, summary["receipt_sha256"])

    def test_memory_and_transfer_assumptions_remain_separate(self):
        one = plan.residency(host_gib=512)["models"]
        two = plan.residency(gpus=2, hit_rate=.5, bandwidth_gbs=48)["models"]
        self.assertEqual(one[SMALL]["formats"]["nvfp4"]["layers"], 40)
        self.assertEqual(one[SMALL]["formats"]["mxfp8"]["layers"], 8)
        self.assertEqual(one[ERGO]["formats"]["mxfp4"]["layers"], 63)
        self.assertEqual(one[ERGO]["active_bytes_per_token"], (2 * 8192 * 4096 * (1/2 + 1/32) + 8192*4)*8*63)
        self.assertEqual(one[SMALL]["active_bytes_per_token"], 7835224576)
        for key in one:
            self.assertFalse(two[key]["full_fits_balanced"])
            self.assertLess(two[key]["min_offloaded_bytes"], one[key]["min_offloaded_bytes"])
            self.assertAlmostEqual(two[key]["transfer_ms_per_token"], one[key]["transfer_ms_per_token"] / 4)
        for bad in ({"bandwidth_gbs": 0}, {"host_gib": -1}, {"hit_rate": math.nan}, {"gpus": 0},
                    {"reserve_gib": 64}, {"hit_rate": 1.1}):
            with self.assertRaises(ValueError):
                plan.residency(**bad)
