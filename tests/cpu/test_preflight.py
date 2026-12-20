import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from cdna2.cache import inspect_pass_caches
from cdna2.compat import check_release
from cdna2.io import save, sha
from cdna2.runtime import runtime, site_hash, verified_site
from cdna2.plugin import parse_profiles
from cdna2.precision import constructed_formats
from cdna2.sample_checks import prefixes
from cdna2.stage import inspect_site


class PreflightTests(unittest.TestCase):
    def test_empty_or_changed_release_cannot_certify(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "vllm").mkdir()
            (root / "vllm/plugins.py").write_text("# def load_general_plugins():")
            with self.assertRaisesRegex(ValueError, "exact vLLM"):
                check_release(root)
            with self.assertRaisesRegex(ValueError, "backend contents"):
                inspect_site(root)

    def test_staged_wheel_and_site_are_bound_to_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            site = root / "site"
            backend = site / "cdna2_inkling/loop.py"
            backend.parent.mkdir(parents=True)
            backend.write_text("pass")
            wheel = root / "mi210_campaign-0.1.0-py3-none-any.whl"
            wheel.write_bytes(b"wheel")
            save(root / "build.json", {"runtime": runtime(), "site_hash": site_hash(site),
                                       "wheel": wheel.name, "wheel_sha256": sha(wheel)})
            self.assertEqual(verified_site(site), site_hash(site))
            wheel.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                verified_site(site)
            backend.write_text("different")
            with self.assertRaisesRegex(ValueError, "manifest"):
                verified_site(site)

    def test_incomplete_or_over_budget_prefixes_fail_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            save(Path(temp) / "samples.json", {"reserved_bytes": 10, "sources": []})
            for cap, message in [(1, "transfer cap"), (10, "prefix manifest")]:
                with self.assertRaisesRegex(ValueError, message):
                    list(prefixes(temp, cap))

    def test_parse_profiles_through_frontend(self):
        parser = Mock()
        frontend = NS(make_arg_parser=lambda p: parser, validate_parsed_serve_args=Mock())
        def parse(args):
            return NS(model_tag=args[0], tensor_parallel_size=1,
                      speculative_config=(json.loads(args[args.index("--speculative-config") + 1])
                                          if "--speculative-config" in args else None),
                      enforce_eager="--enforce-eager" in args,
                      enable_prefix_caching="--enable-prefix-caching" in args)
        parser.parse_args.side_effect = parse
        with patch.dict(sys.modules, {"vllm.entrypoints.common.cli_args": frontend,
                                      "vllm.utils.argparse_utils": NS(FlexibleArgumentParser=Mock())}):
            profiles = parse_profiles()
            self.assertEqual([p["mode"] for p in profiles if p["dflash2"]], ["eager", "decode-graph"])
            self.assertEqual([p["mode"] for p in profiles if p["method"] == "dspark"], ["eager", "decode-graph"])
            self.assertEqual(frontend.validate_parsed_serve_args.call_count, 8)
            parser.parse_args.side_effect = SystemExit(2)
            with self.assertRaisesRegex(RuntimeError, "rejected"):
                parse_profiles()

    def test_actual_expert_tensors_must_match_declared_format(self):
        def layer(nv):
            experts = NS(hidden_size=64, intermediate_size=32)
            for proj, k in (("w13", 64), ("w2", 32)):
                weight = NS(dtype="torch.uint8" if nv else "torch.float8_e4m3fn", shape=(2, 8, k // 2 if nv else k))
                scale = NS(dtype="torch.float8_e4m3fn" if nv else "torch.uint8", shape=(2, 8, k // (16 if nv else 32)))
                setattr(experts, proj + "_weight", weight)
                setattr(experts, proj + "_weight_scale", scale)
                if nv:
                    setattr(experts, proj + "_weight_amax", object())
                    setattr(experts, proj + "_weight_outer_scale_denominator", object())
            return NS(mlp=NS(experts=experts))
        layers = [layer(True), layer(False)]
        formats = ("nvfp4", "mxfp8")
        self.assertEqual(constructed_formats(layers, formats), formats)
        with self.assertRaises(ValueError):
            constructed_formats(layers, formats[::-1])
        layers[1].mlp.experts.w2_weight_scale.shape = (2, 8, 2)
        with self.assertRaisesRegex(ValueError, "layer 1 w2"):
            constructed_formats(layers, formats)
        del layers[0].mlp.experts.w13_weight_outer_scale_denominator
        with self.assertRaisesRegex(ValueError, "layer 0 w13"):
            constructed_formats(layers, formats)

    def test_unique_loop_cache_owners(self):
        cfg = NS(num_hidden_layers=1, loop_share_cache=False, layer_visit_ids=lambda _: [0, 1, 2])
        layer = NS(attn=NS(prefix="a", pass_caches=[NS(prefix="a1"), NS(prefix="a2")]),
                   conv_states=[NS(prefix=f"c{i}") for i in range(3)])
        self.assertEqual(inspect_pass_caches([layer], cfg), [3])
        layer.conv_states[2] = layer.conv_states[1]
        with self.assertRaisesRegex(ValueError, "Shared"):
            inspect_pass_caches([layer], cfg)
        layer.attn.pass_caches.pop()
        with self.assertRaisesRegex(ValueError, "Missing"):
            inspect_pass_caches([layer], cfg)
