import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from cdna2 import backend, campaign, plugin, stage
from cdna2.cache import get_kv_cache_config
from cdna2.io import read, save, save_rows, sha
from cdna2.plan import make_queue
from cdna2.precision import expert_formats
from cdna2.report import compare
from cdna2.runtime import check_version, runtime, site_hash
from cdna2.serve import serve_command, worker_evidence


def group(layer, fmt):
    nv = fmt == "nvfp4"
    act = {"block_size": 16 if nv else 32, "rounding": "nearest",
           "scale_dtype": "float8_e4m3fn" if nv else "ue8m0", "format": "nvfp4_e2m1" if nv else "mxfp8_e4m3"}
    if nv:
        act.update(amax_type="per_token", scale_selection_rule="fouroversix_mae")
    return {"compute_dtype": fmt, "output_dtype": "uint8" if nv else "float8_e4m3fn",
            "weight_transform": fmt + "_nearest", "weight_block_shape": [1, 16] if nv else [32, 32],
            "weight_scale_format": "amax_denominator" if nv else None,
            "required_activation_quantization": act,
            "tensors": [f"model.llm.layers.{layer}.mlp.experts.{op}_weight" for op in ("w13", "w2")]}


def sidecar(*groups):
    return {"quant_method": "inkling2", "model": {"parameter_groups": list(groups)}}


class PluginTests(unittest.TestCase):
    def test_version_guard(self):
        with patch("cdna2.runtime.version", return_value=runtime()["vllm"] + "+rocm"):
            self.assertTrue(check_version().endswith("+rocm"))
        for bad in ("0.34.0+inkling.16", runtime()["vllm"] + "rc1"):
            with patch("cdna2.runtime.version", return_value=bad), self.assertRaises(RuntimeError):
                check_version()

    def test_activation_is_explicit_and_gfx90a_only(self):
        plugin._register.cache_clear()
        self.addCleanup(plugin._register.cache_clear)
        model = Mock()
        quant = Mock()
        register_spec = Mock()
        platform = NS(is_rocm=lambda: True)
        modules = {"vllm": NS(ModelRegistry=model), "vllm.platforms": NS(current_platform=platform),
                   "vllm.v1.worker.gpu.spec_decode.speculator_config": NS(register_speculative_method=register_spec),
                   "vllm.platforms.rocm": NS(on_gfx90a=lambda: False),
                   "vllm.model_executor.layers.quantization": NS(register_quantization_config=quant,
                                                                  QuantizationConfig=object)}
        with patch.dict(sys.modules, modules), patch.dict(os.environ, CDNA2_INKLING="0"), \
                patch("cdna2.plugin.check_version"):
            plugin.register()
            model.register_model.assert_not_called()
            os.environ["CDNA2_INKLING"] = "1"
            with self.assertRaisesRegex(RuntimeError, "gfx90a"):
                plugin.register()
            modules["vllm.platforms.rocm"].on_gfx90a = lambda: True
            plugin.register()
            plugin.register()
            self.assertEqual(model.register_model.call_count, 3)
            for arch, module in plugin.ARCHITECTURES.items():
                model.register_model.assert_any_call(arch, f"{module}:{arch}")
            quant.assert_called_once_with(plugin.METHOD)
            register_spec.assert_called_once_with("cdna2_dflash2", "cdna2.dflash_config.MiniDFlashConfig")
            cls = quant.return_value.call_args.args[0]
            config = NS(architectures=["Inkling2LoopForConditionalGeneration"], text_config=NS(num_hidden_layers=2))
            self.assertIsNone(cls.override_quantization_method({}, None, NS(architectures=["Other"])))
            self.assertIsNone(cls.override_quantization_method({}, None, NS(architectures=["Inkling2DSparkModel"])))
            self.assertEqual(cls.override_quantization_method({}, None, config), plugin.METHOD)
            with self.assertRaises(ValueError):
                cls.override_quantization_method({}, "fp8", config)
            with tempfile.TemporaryDirectory() as tmp:
                save(Path(tmp) / "hf_quant_config.json", sidecar(group(0, "nvfp4"), group(1, "mxfp8")))
                instance = cls.from_config({"quant_method": "modelopt"})
                instance.maybe_update_config(tmp, hf_config=config)
                self.assertEqual(instance.formats, ("nvfp4", "mxfp8"))

    def test_layer_coverage_and_recipe(self):
        nv = group(0, "nvfp4")
        mx = group(1, "mxfp8")
        self.assertEqual(expert_formats(sidecar(mx, nv), 2), ("nvfp4", "mxfp8"))
        for broken in (sidecar(nv), sidecar(nv, mx, mx),
                       sidecar(nv, dict(mx, tensors=mx["tensors"][:1])),
                       sidecar(nv, dict(mx, weight_transform="cast")),
                       sidecar(nv, dict(mx, compute_dtype="unknown")),
                       sidecar(nv, dict(mx, required_activation_quantization=None)),
                       sidecar(nv, group(2, "mxfp8"))):
            with self.assertRaises(ValueError):
                expert_formats(broken, 2)

    def test_first_and_extra_pass_cache_managers(self):
        managers = NS(FullAttentionManager=Mock(), SlidingWindowManager=Mock())
        config = NS(cache_config=NS(block_size=16, cache_dtype="auto"), model_config=NS(dtype="bfloat16"))
        with patch.dict(sys.modules, {"vllm.v1.core.single_type_kv_cache_manager": managers,
                                      "vllm.v1.kv_cache_interface": NS(AttentionSpec=NS)}):
            for extra in ({}, {"is_local": True}, {"is_local": False}):
                layer = NS(num_kv_heads=8, head_dim=128, sliding_window=1024, **extra)
                get_kv_cache_config(layer, config)
            self.assertEqual(managers.FullAttentionManager.layer_config.call_count, 1)
            self.assertEqual(managers.SlidingWindowManager.layer_config.call_count, 2)
            config.cache_config.cache_dtype = "fp8"
            with self.assertRaises(ValueError):
                get_kv_cache_config(layer, config)

    def test_assemble_plugin_without_git_or_network(self):
        with tempfile.TemporaryDirectory() as tmp, \
                patch("urllib.request.urlopen", side_effect=AssertionError("network")), \
                patch("subprocess.run", side_effect=AssertionError("external command")):
            root = Path(tmp)
            stage.assemble(root / "stock")
            self.assertEqual(stage.check_tree(root / "stock", "stock"), backend.stock_sources())
            tuned = (2, "lut-32x128+lut-32x64", read(stage.ROOT / "scripts/mini-mi210-linear.json"), 3)
            stage.assemble(root / "measured", *tuned)
            stage.assemble(root / "mini-parity", *tuned, mini_parity=True)
            base = stage.check_tree(root / "measured", "measured")
            parity = stage.check_tree(root / "mini-parity", "mini-parity")
            self.assertEqual([k for k in base if base[k] != parity[k]], ["ops/attention.py"])

    def test_reject_changed_parity_source_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            variant = root / "variant"
            shutil.copytree(backend.MINI_PARITY, variant)
            (variant / "ops/attention.py").write_text("# changed")
            with patch.object(backend, "MINI_PARITY", variant), self.assertRaisesRegex(ValueError, "source drift"):
                stage.assemble(root / "site", 2, "lut-32x128+lut-32x64",
                               read(stage.ROOT / "scripts/mini-mi210-linear.json"), 3, mini_parity=True)
            self.assertFalse((root / "site").exists())

    def test_reject_backend_drift_before_writing_any_modules(self):
        for change in ("modified", "missing", "extra"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "sources"
                shutil.copytree(backend.STOCK, root)
                module = root / "ops/vision.py"
                if change == "modified":
                    module.write_text("# modified")
                elif change == "missing":
                    module.unlink()
                else:
                    (root / "extra.py").write_text("pass")
                dest = Path(tmp) / "cdna2_inkling"
                with patch.object(backend, "STOCK", root), self.assertRaisesRegex(ValueError, "stock backend source drift"):
                    stage.assemble(dest, mini_expert_warps=2)
                self.assertFalse(dest.exists())

    def test_legacy_revision_is_independent_of_local_plugin(self):
        lock = runtime()
        self.assertEqual(lock["inkling_revision"], "db9e2b9628f90a33655f3102c94108b59c0348cc")
        self.assertTrue(lock["inkling_tag"].endswith(":v0.34.0-inkling.16"))
        self.assertNotIn("backend_sources", lock)
        self.assertNotIn("inkling_gitlab", lock)


class RuntimeTests(unittest.TestCase):
    def test_require_dispatch_and_correct_precision_on_every_rank(self):
        trial = {"tp": 2, "shape": {"loop_passes": 3}}
        formats = ("nvfp4", "mxfp8")
        version = runtime()["vllm"]
        row = {"model": "cdna2.mini", "experts": "cdna2_inkling.moe", "vllm": version,
               "formats": formats, "loop_passes": 3}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save(root / "worker-0.json", dict(row, rank=0))
            with self.assertRaises(FileNotFoundError):
                worker_evidence(trial, root, formats, version)
            save(root / "worker-1.json", dict(row, rank=1, formats=formats[::-1]))
            with self.assertRaisesRegex(ValueError, "worker 1"):
                worker_evidence(trial, root, formats, version)
            save(root / "worker-1.json", dict(row, rank=1))
            self.assertEqual(len(worker_evidence(trial, root, formats, version)), 2)

    def test_default_is_stock_plus_plugin(self):
        jobs = make_queue({"gpu_ids": [0], "profile": True})
        self.assertEqual([job["kind"] for job in jobs[:2]], ["device", "plugin"])
        self.assertEqual({job["image"] for job in jobs}, {runtime()["stock_image"]})
        self.assertFalse(any(job["kind"] in {"diagnostic", "gate"} for job in jobs))
        self.assertEqual({job["row_group"] for job in jobs if job["kind"] == "components"}, {1})
        for job in jobs:
            if job["kind"] in {"mini", "profile"}:
                self.assertEqual(job["runtime"], "plugin")
                self.assertIn("--disable-extensible-kv-cache", serve_command(job))
                self.assertIn("--model-impl", serve_command(job))

    def test_legacy_is_opt_in_and_never_cross_paired(self):
        cfg = {"gpu_ids": [0, 1], "inkling_image_id": "sha256:" + "a" * 64, "enable_tp2": True}
        jobs = make_queue(cfg)
        for job in jobs:
            image = campaign.image_for(job, cfg)
            self.assertEqual(image, cfg["inkling_image_id"] if job["runtime"] == "legacy" else runtime()["stock_image"])
        eager = [job for job in jobs if job.get("candidate") == "eager" and job["tp"] == 1]
        self.assertEqual(len(eager), 2)
        self.assertNotEqual(eager[0]["pair"], eager[1]["pair"])
        self.assertEqual(compare({"trial": eager[0]}, {"trial": eager[1]}, False)["reason"], "unmatched runtime")
        self.assertTrue(any(job["runtime"] == "plugin" and job.get("tp") == 2 for job in jobs))

    def test_failed_plugin_blocks_only_plugin_models(self):
        jobs = make_queue({"gpu_ids": [0]})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            save_rows(path / "queue.jsonl", jobs)
            for job, verdict in zip(jobs[:2], ["pass", "failed"]):
                attempt = path / "trials" / job["id"] / "1"
                save(attempt / "config.json", job)
                save(attempt / "status.json", {"verdict": verdict, "hashes": {"config.json": sha(attempt / "config.json")}})
            mini = next(j for j in jobs if j["kind"] == "mini")
            self.assertEqual(campaign.available(mini, {}, False, path)[0], "blocked")
            self.assertIsNone(campaign.available(jobs[2], {}, False, path))

    def test_docker_plugin_mount_and_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            site = Path(tmp)
            backend = site / "cdna2_inkling/loop.py"
            backend.parent.mkdir()
            backend.write_text("pass")
            config = {"gpu_ids": [0], "plugin_directory": str(site), "plugin_hash": site_hash(site)}
            stock, probe = make_queue(config)[:2]
            with patch("cdna2.campaign.os", NS(name="posix")), patch("cdna2.campaign.code_hash", return_value="a"), \
                    patch("cdna2.campaign.subprocess.run", return_value=NS(returncode=0)):
                def args(job):
                    return campaign.docker_args(job, config, site, "test", "test")
                self.assertNotIn("CDNA2_INKLING=1", args(stock))
                self.assertIn("CDNA2_INKLING=1", args(probe))
                self.assertIn("VLLM_PLUGINS=cdna2", args(probe))
                self.assertIn("PYTHONPATH=/opt/cdna2", args(probe))
                backend.write_text("changed")
                with self.assertRaisesRegex(ValueError, "changed"):
                    args(probe)
