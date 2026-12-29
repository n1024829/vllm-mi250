from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from scripts.nano_c4_geometry import CALLS, Launch, geometry
from vllm_cdna2.models import mistral5_nano as nano

OPTIONS = dict(num_warps=1, num_stages=1, enable_fp_fusion=False)


class Kernel:
    def __init__(self, *, spills=0, waves=None):
        self.spills = spills
        self.waves = waves

    def __getitem__(self, grid):
        def run(*args, **kw):
            return SimpleNamespace(
                grid=grid,
                args=args,
                options=kw,
                n_spills=self.spills,
                metadata=SimpleNamespace(num_warps=self.waves or kw["num_warps"]),
            )

        return run


@pytest.mark.parametrize("candidate", (False, True))
def test_four_row_plan(candidate):
    kernel = Kernel()
    modules = dict(
        ordered_attention=SimpleNamespace(_score=kernel, _mix=kernel),
        ordered_device=SimpleNamespace(_step=kernel),
        ordered_mx=SimpleNamespace(_expert_four=kernel),
    )
    buf = SimpleNamespace(shape=(4, 3072))
    with patch.multiple(nano, create=True, **modules):
        attention = nano.ordered_attention
        experts = nano.ordered_mx
        with geometry(buf, candidate=candidate) as counts:
            for j in range(512):
                c = nano.ordered_device._step[24, 4](*([None] * 5), j % 4, **OPTIONS)
                assert c.grid == (24, 4) and c.options == OPTIONS
            for op, waves in ((attention._score, 8), (attention._mix, 4)):
                for _ in range(8):
                    c = op[4, 16](None, None, None, None, 128, **OPTIONS)
                    assert c.grid == (4, 16) and c.options == dict(
                        OPTIONS, num_warps=waves if candidate else 1
                    )
            for k, n, repeat in ((768, 4096, 10), (4096, 768, 1)):
                ids = SimpleNamespace(shape=(1, 10))
                args = (None, None, None, ids, None, k, n, repeat)
                width, waves = (8, 2) if candidate and repeat == 1 else (16, 1)
                for _ in range(112):
                    c = experts._expert_four[10, n // 16](*args, 16, False, STORAGE=0, **OPTIONS)
                    assert c.grid == (10, n // width) and c.args == (*args, width, False)
                    assert c.options == dict(OPTIONS, STORAGE=0, num_warps=waves)
        assert counts == CALLS
        with pytest.raises(ValueError, match="Incomplete"), geometry(buf, candidate=candidate):
            pass
        with pytest.raises(RuntimeError, match="abort"), geometry(buf, candidate=candidate):
            raise RuntimeError("abort")
        for group in modules.values():
            assert all(k is kernel for k in vars(group).values())
        for rows in (0, 1, 2, 3, 5):
            with (
                pytest.raises(ValueError, match="four-row"),
                geometry(SimpleNamespace(shape=(rows, 3072)), candidate=candidate),
            ):
                pass


def test_reject_drift_before_counting():
    counts = Counter()
    for kernel in (Kernel(waves=1), Kernel(spills=1)):
        with pytest.raises(ValueError):
            Launch(kernel, "score", True, counts)[4, 16](128, **OPTIONS)
    for grid, n, settings in (
        ((1, 16), 128, {}),
        ((4, 16), 2048, {}),
        ((4, 16), 128, dict(enable_fp_fusion=True)),
    ):
        with pytest.raises(ValueError):
            Launch(Kernel(), "mix", True, counts)[grid](n, **dict(OPTIONS, **settings))
    for rows, width, storage in ((4, 16, 0), (1, 8, 0), (1, 16, 16)):
        with pytest.raises(ValueError):
            Launch(Kernel(), "expert", True, counts)[10, 48](
                None,
                None,
                None,
                SimpleNamespace(shape=(rows, 10)),
                None,
                4096,
                768,
                1,
                width,
                False,
                STORAGE=storage,
                **OPTIONS,
            )
    assert not counts
