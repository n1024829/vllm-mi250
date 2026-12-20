import math
import unittest

from vllm_cdna2 import oracle
from vllm_cdna2.catalog import MINI, models
from vllm_cdna2.kernels.common.reference import numerics as n
from vllm_cdna2.kernels.common.reference import reference as ref


class NumericsTests(unittest.TestCase):
    def test_exhaustive_grids_and_ties(self):
        for grid in (n.E2M1, n.E4M3):
            for i, value in enumerate(grid):
                self.assertEqual(n.nearest(-value, grid), -value)
                if i:
                    mid = (grid[i - 1] + value) / 2
                    self.assertEqual(n.nearest(mid, grid), grid[i - i % 2])
            self.assertEqual(math.copysign(1, n.nearest(-0.0, grid)), -1)
        for i in range(256):
            self.assertEqual(math.isnan(ref.e4m3fn(i)), i in (127, 255))
            self.assertEqual(math.isnan(ref.e8m0(i)), i == 255)
            self.assertEqual(ref.pack(ref.unpack(bytes([i]), 2)), bytes([i]))
        self.assertEqual(n.bf16(1 + 2**-8), 1)
        self.assertEqual(n.bf16(1 + 3 * 2**-8), 1 + 2**-6)

    def test_block_boundaries_and_invalid_scales(self):
        for fmt in ("nvfp4", "mxfp4", "mxfp8"):
            nv = fmt == "nvfp4"
            size = 16 if nv else 32
            k = size + 1
            packed = bytes([56] * k) if fmt == "mxfp8" else ref.pack([2] * k)
            scales = bytes([56, 64] if nv else [127, 128])
            decoded = ref.decode(packed * 2, scales * 2, n=2, k=k, fmt=fmt, outer=2 if nv else 1)
            self.assertEqual(decoded, [([2] * size + [4]) if nv else ([1] * size + [2])] * 2)
            for wrong in (b"", b"\xff\xff", scales + b"x"):
                with self.assertRaises(ValueError):
                    ref.decode(packed, wrong, n=1, k=k, fmt=fmt)
        with self.assertRaises(ValueError):
            ref.unpack(b"\xf1", 1)
        with self.assertRaises(ValueError):
            ref.decode(b"\x22", b"\x80", n=1, k=2, fmt="mxfp4", outer=2)

    def test_activation_rounding_and_padding(self):
        for fmt in ("nvfp4", "mxfp8"):
            self.assertEqual(n.activation([0.0] * 33, fmt)[0], [0.0] * 33)
            for invalid in (math.nan, math.inf, -math.inf):
                with self.assertRaises(ValueError):
                    n.activation([invalid], fmt)
        values, scale = n.activation([1, -1, 0], "nvfp4")
        self.assertEqual(values, [1536, -1536, 0])
        self.assertAlmostEqual(scale, 1 / 1536)
        values, scale = n.activation([448, 1.0625, 1.1875] + [0] * 29 + [896, 2.125], "mxfp8")
        self.assertEqual(values[:3], [448, 1, 1.25])
        self.assertEqual(values[-2:], [896, 2])
        self.assertEqual(scale, 1)
        self.assertEqual(
            n.activation([6, -6, 0.25, -0.75, 1.25, 1.75, 2.5, -3.5, 5, 0, 1, -1, 2, -2, 3, -3], "nvfp4")[0][
                :4
            ],
            [1536, -1536, 0, -256],
        )

    def test_router_bias_ties_empty_shards_and_skew(self):
        for width in (128, 256, 384):
            bias = [0.0] * width
            bias[-1] = 2
            ids, weights = n.route([0] * width, bias, 8, 8)
            self.assertEqual(ids, [width - 1, *range(7)])
            self.assertEqual(weights, [1] * 8)
            middle = width // 2
            self.assertEqual(
                n.shard_slots([middle - 1, middle, middle, width - 1], width, 2),
                [[(0, middle - 1)], [(1, 0), (2, 0), (3, middle - 1)]],
            )
            self.assertEqual(n.shard_slots([0, 0], width, 2)[1], [])
        self.assertAlmostEqual(sum(n.route([-1000.0, -1001.0], [0, 0], 2, 8)[1]), 8)
        with self.assertRaises(ValueError):
            n.shard_slots([128], 128, 2)

    def test_loop_visits_and_format_transition(self):
        cfg = models()[MINI]["config"]["text_config"]
        order = n.visits(cfg)
        self.assertEqual(len(order), len(set(order)))
        self.assertEqual(len(order), 48)
        self.assertEqual(
            [order[i] for i in (5, 6, 18, 30, 42, 44)], [(5, 0), (6, 0), (6, 1), (6, 2), (18, 0), (20, 0)]
        )
        self.assertEqual(sum(i >= 20 for i, _ in order), 4)

    def test_interleaved_gate_up_and_shared_expert_order(self):
        unit = [[1.0, 0.0], [0.0, 1.0]]
        stage = n.expert([2.0, -1.0], unit, [[1.0], [-1.0]], caps=(0, 0), gamma=2)
        self.assertAlmostEqual(stage["down"][0], -4 / (1 + math.exp(-2)))
        routed = n.expert([2.0, -1.0], unit, unit, norm=[2.0, 1.0], gamma=0.5)
        shared = n.expert([-2.0, 1.0], unit, unit, norm=[1.0, 3.0])
        self.assertEqual(routed["activation"], [4.0, 0.0])
        result = n.combine([routed["down"]] * 2, shared["down"])
        self.assertAlmostEqual(result[0], 2 * math.sqrt(2))
        self.assertAlmostEqual(result[1], 3 * math.sqrt(2))

    def test_reference_logsumexp_and_provenance(self):
        score, top = oracle.score_logits([10001, 10000], 1)
        self.assertAlmostEqual(score, -math.log1p(math.e))
        data = dict(
            oracle.recipe(),
            schema_version=1,
            implementation="publisher-independent",
            independent=True,
            source_sha256="a" * 64,
            cases=[{"id": "test", "token_ids": [0, 1], "target_logprobs": [score], "top": [top]}],
        )
        self.assertEqual(oracle.validate(data), data)
        diagnostic = dict(data, diagnostic=True)
        with self.assertRaisesRegex(ValueError, "Diagnostic scores"):
            oracle.validate(diagnostic)
        self.assertEqual(oracle.validate(diagnostic, allow_diagnostic=True), diagnostic)
        for changes in (
            {"revision": "bad"},
            {"implementation": "vLLM"},
            {"activation": "bf16"},
            {"loop_passes": 1},
            {"independent": False},
            {"cases": data["cases"] * 2},
        ):
            with self.assertRaises(ValueError):
                oracle.validate(dict(data, **changes))
        for value in (float("nan"), 0.2, -5):
            with self.assertRaises(ValueError):
                oracle.validate(dict(data, cases=[dict(data["cases"][0], target_logprobs=[value])]))
