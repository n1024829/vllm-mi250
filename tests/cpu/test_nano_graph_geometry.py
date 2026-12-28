from collections import Counter
from types import SimpleNamespace
from unittest import TestCase

from scripts.nano_graph_geometry import Geometry, Launch
from vllm_cdna2.models.mistral5_nano.kernel_search import EXPERTS

OPTS = dict(num_warps=1, num_stages=1, enable_fp_fusion=False)


class Capture:
    def __getitem__(self, grid):
        return lambda *args, **kw: (grid, args, kw)


class TestGeometry(TestCase):
    def test_selected_launches(self):
        for trial in (False, True):
            counts = Counter()
            for op, waves in (("score", 8), ("mix", 4), ("gdp", 1)):
                kernel = Launch(Capture(), op, trial, counts)
                grid = (24, 4) if op == "gdp" else (1, 16)
                args = (1, 2, 3, 4, 5, 3, True) if op == "gdp" else (1, 2, 3, 4, 2048)
                self.assertEqual(
                    kernel[grid](*args, **OPTS), (grid, args, dict(OPTS, num_warps=waves if trial else 1))
                )
            for key, width in (("w1", 32), ("w2", 8)):
                kernel = Launch(Capture(), "expert", trial, counts)
                k, n, r = EXPERTS[key]
                ids = SimpleNamespace(shape=(1, 10))
                args = (1, 2, 3, ids, 5, k, n, r, 16, False)
                tile = width if trial else 16
                self.assertEqual(
                    kernel[(10, n // 16)](*args, STORAGE=0, **OPTS),
                    (
                        (10, n // tile),
                        (*args[:8], tile, False),
                        dict(OPTS, STORAGE=0, num_warps=2 if trial else 1),
                    ),
                )
            self.assertEqual(counts, dict(gdp=1, score=1, mix=1, w1=1, w2=1))

    def test_guard_before_launch(self):
        state = Geometry(candidate=True)
        for grid, options in (((4, 16), OPTS), ((1, 16), dict(OPTS, enable_fp_fusion=True))):
            with self.assertRaises(ValueError):
                Launch(Capture(), "score", True, state.counts)[grid](1, 2, 3, 4, 128, **options)
        with self.assertRaises(ValueError):
            Launch(Capture(), "expert", True, state.counts)[(10, 256)](
                1, 2, 3, 4, 5, 768, 4096, 10, 16, True, STORAGE=16, **OPTS
            )
        self.assertEqual(state.counts, {})
        with self.assertRaises(ValueError):
            state.note_replays(1)
