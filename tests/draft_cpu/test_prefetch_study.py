import numpy as np
import pytest
import torch

from tests.helpers.prefetch_bench import prepare
from tests.helpers.prefetch_traffic import forecasts, traffic


@pytest.mark.parametrize("tokens,tiles,pairs", [(1, 1, 1), (16, 1, 1), (17, 2, 1), (32, 2, 1), (33, 3, 2)])
def test_load_counts(tokens, tiles, pairs):
    ids = np.broadcast_to(np.arange(8), (2, tokens, 8))
    totals = traffic(ids, [(0, 0), (20, 0)])
    assert totals["tiles"] == 16 * tiles and totals["paired_tiles"] == 16 * pairs
    once = 8 * 2304 * (2304 + 1152) * (18 + 33) // 32
    assert totals["unique_bytes"] == once
    assert totals["grouped_bytes"] == tiles * once
    assert totals["paired_bytes"] == pairs * once
    assert totals["w2_first_fragment"] == 8 * 2304 * (72 + 66)


def test_disjoint_prompts_are_never_their_own_training_set():
    arrays = {name: np.broadcast_to(np.arange(8) + start, (3, 16, 8)) for name, start in (("a", 0), ("b", 8))}
    rows = forecasts(arrays, sorted(arrays), [(0, 0), (1, 0), (0, 1)])
    assert rows["frequency"]["hits"] == rows["transition"]["hits"] == 0
    assert rows["earlier_pass"]["precision"] == rows["previous_token"]["precision"] == 1
    assert rows["ranked_loop_2"]["precision"] == 1 and rows["ranked_loop_2"]["coverage"] == 0.25
    assert rows["group_8_loop"]["predictions"] == 32 and rows["group_8_loop"]["coverage"] == 1


def test_benchmark_arguments_without_device():
    a, b = ["nv" + p + "_single_lut_s1" for p in ("13", "2")]
    x, y = ["nv" + p + "_pair_int_next" for p in ("13", "2")]
    rows = {
        k: {"constants": {"K": 2304 if k == a else 1152, "N": 2304, "REPEAT": 8 if k == a else 1}}
        for k in (a, b)
    }
    job = dict(tokens=512, fmt="nv", kind="expert", control=[a, b], candidate=["plan_376", x, y])
    launches, outputs, plan = prepare(torch, job, rows, "meta")
    assert [tuple(v.shape) for v in outputs] == [(4096, 2304)] * 2
    assert launches[x][0] == launches[y][0] == (376, 72)
    assert launches[x][1][0] is launches[y][1][0] is plan[0]
    assert launches[a][1][0] is launches[x][1][1]
    assert launches[a][1][0].shape == (512, 2304)
    assert launches[b][1][0].shape == (4096, 1152)
