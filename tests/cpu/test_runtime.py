import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from vllm_cdna2 import plugin
from vllm_cdna2.io import save
from vllm_cdna2.models.inkling2.cache import get_kv_cache_config
from vllm_cdna2.models.inkling2.precision import expert_formats
from vllm_cdna2.runtime import check_version, runtime
from vllm_cdna2.serve import worker_evidence


def group(layer, fmt):
    nv = fmt == "nvfp4"
    act = {
        "block_size": 16 if nv else 32,
        "rounding": "nearest",
        "scale_dtype": "float8_e4m3fn" if nv else "ue8m0",
        "format": "nvfp4_e2m1" if nv else "mxfp8_e4m3",
    }
    if nv:
        act.update(amax_type="per_token", scale_selection_rule="fouroversix_mae")
    return {
        "compute_dtype": fmt,
        "output_dtype": "uint8" if nv else "float8_e4m3fn",
        "weight_transform": fmt + "_nearest",
        "weight_block_shape": [1, 16] if nv else [32, 32],
        "weight_scale_format": "amax_denominator" if nv else None,
        "required_activation_quantization": act,
        "tensors": [f"model.llm.layers.{layer}.mlp.experts.{op}_weight" for op in ("w13", "w2")],
    }


def sidecar(*groups):
    return {"quant_method": "inkling2", "model": {"parameter_groups": list(groups)}}


class PluginTests(unittest.TestCase):
    def test_version_guard(self):
        with patch("vllm_cdna2.runtime.version", return_value=runtime()["vllm"] + "+rocm"):
            self.assertTrue(check_version().endswith("+rocm"))
        for bad in ("0.34.0+inkling.16", runtime()["vllm"] + "rc1"):
            with patch("vllm_cdna2.runtime.version", return_value=bad), self.assertRaises(RuntimeError):
                check_version()

    def test_activation_is_explicit_and_gfx90a_only(self):
        plugin._register.cache_clear()
        self.addCleanup(plugin._register.cache_clear)
        model = Mock()
        quant = Mock()
        register_spec = Mock()
        platform = NS(is_rocm=lambda: True)
        modules = {
            "vllm": NS(ModelRegistry=model),
            "vllm.platforms": NS(current_platform=platform),
            "vllm.v1.worker.gpu.spec_decode.speculator_config": NS(register_speculative_method=register_spec),
            "vllm.platforms.rocm": NS(on_gfx90a=lambda: False),
            "vllm.model_executor.layers.quantization": NS(
                register_quantization_config=quant, QuantizationConfig=object
            ),
        }
        with (
            patch.dict(sys.modules, modules),
            patch.dict(os.environ, VLLM_CDNA2_ENABLE="0"),
            patch("vllm_cdna2.plugin.check_version"),
        ):
            plugin.register()
            model.register_model.assert_not_called()
            os.environ["VLLM_CDNA2_ENABLE"] = "1"
            with self.assertRaisesRegex(RuntimeError, "gfx90a"):
                plugin.register()
            modules["vllm.platforms.rocm"].on_gfx90a = lambda: True
            plugin.register()
            plugin.register()
            self.assertEqual(model.register_model.call_count, 3)
            for arch, module in plugin.ARCHITECTURES.items():
                model.register_model.assert_any_call(arch, f"{module}:{arch}")
            quant.assert_called_once_with(plugin.METHOD)
            register_spec.assert_called_once_with(
                "cdna2_dflash2", "vllm_cdna2.models.inkling2_mini.dflash_config.MiniDFlashConfig"
            )
            cls = quant.return_value.call_args.args[0]
            config = NS(
                architectures=["Inkling2LoopForConditionalGeneration"], text_config=NS(num_hidden_layers=2)
            )
            self.assertIsNone(cls.override_quantization_method({}, None, NS(architectures=["Other"])))
            self.assertIsNone(
                cls.override_quantization_method({}, None, NS(architectures=["Inkling2DSparkModel"]))
            )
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
        for broken in (
            sidecar(nv),
            sidecar(nv, mx, mx),
            sidecar(nv, dict(mx, tensors=mx["tensors"][:1])),
            sidecar(nv, dict(mx, weight_transform="cast")),
            sidecar(nv, dict(mx, compute_dtype="unknown")),
            sidecar(nv, dict(mx, required_activation_quantization=None)),
            sidecar(nv, group(2, "mxfp8")),
        ):
            with self.assertRaises(ValueError):
                expert_formats(broken, 2)

    def test_first_and_extra_pass_cache_managers(self):
        managers = NS(FullAttentionManager=Mock(), SlidingWindowManager=Mock())
        config = NS(cache_config=NS(block_size=16, cache_dtype="auto"), model_config=NS(dtype="bfloat16"))
        with patch.dict(
            sys.modules,
            {
                "vllm.v1.core.single_type_kv_cache_manager": managers,
                "vllm.v1.kv_cache_interface": NS(AttentionSpec=NS),
            },
        ):
            for extra in ({}, {"is_local": True}, {"is_local": False}):
                layer = NS(num_kv_heads=8, head_dim=128, sliding_window=1024, **extra)
                get_kv_cache_config(layer, config)
            self.assertEqual(managers.FullAttentionManager.layer_config.call_count, 1)
            self.assertEqual(managers.SlidingWindowManager.layer_config.call_count, 2)
            config.cache_config.cache_dtype = "fp8"
            with self.assertRaises(ValueError):
                get_kv_cache_config(layer, config)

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
        row = {
            "model": "vllm_cdna2.models.inkling2_mini.mini",
            "experts": "vllm_cdna2.models.inkling2.backend.moe",
            "vllm": version,
            "formats": formats,
            "loop_passes": 3,
        }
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
            save(root / "worker-2.json", dict(row, rank=2))
            with self.assertRaisesRegex(ValueError, "Unexpected worker evidence file worker-2.json"):
                worker_evidence(trial, root, formats, version)
            (root / "worker-2.json").unlink()
            save(root / "worker-1.json", dict(row, rank=True))
            with self.assertRaisesRegex(ValueError, "worker 1"):
                worker_evidence(trial, root, formats, version)
            save(root / "worker-1.json", dict(row, rank=1))
            with self.assertRaisesRegex(ValueError, "Unexpected worker evidence file worker-1.json"):
                worker_evidence(dict(trial, tp=1), root, formats, version)
            four = dict(trial, tp=4)
            save(root / "worker-2.json", dict(row, rank=2))
            with self.assertRaises(FileNotFoundError):
                worker_evidence(four, root, formats, version)
            save(root / "worker-3.json", dict(row, rank=3, formats=formats[::-1]))
            with self.assertRaisesRegex(ValueError, "worker 3"):
                worker_evidence(four, root, formats, version)
            save(root / "worker-3.json", dict(row, rank=3))
            self.assertEqual(len(worker_evidence(four, root, formats, version)), 4)
            for bad in (None, 0, -1, True, "2", 3, 4.0, 8):
                with self.assertRaisesRegex(ValueError, "Expected Mini tensor-parallel size"):
                    worker_evidence(dict(trial, tp=bad), root, formats, version)
