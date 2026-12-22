from dataclasses import replace

import pytest
import torch

from scripts.expert_screen import cases, check_equivalent, fixture


def test_one_tiled_allocation_per_projection():
    seen = []

    class Recorder:
        def __getitem__(self, grid):
            return lambda *a, **kw: seen.append((grid, a, kw))

    for c in cases("mini"):
        small = replace(c, n=64, k=128)
        launch = fixture(small, 8, 2201, Recorder(), device="cpu")
        out = torch.empty((64, 64), dtype=torch.bfloat16)
        for width in (0, 16, 32):
            launch(width, out)()
        control, narrow, wide = seen[-3:]
        assert narrow[0][1] == 4 and wide[0][1] == control[0][1] == 2
        assert narrow[1][1] is narrow[1][2] is wide[1][1]
        assert control[1][1].numel() + control[1][2].numel() == wide[1][1].numel()


def test_poison_and_rollback():
    a = torch.empty(2, dtype=torch.bfloat16)
    b = torch.empty_like(a)
    check_equivalent(lambda: a.zero_(), lambda: b.zero_(), a, b)
    with pytest.raises(RuntimeError, match="mismatch"):
        check_equivalent(lambda: a.zero_(), lambda: b[0].zero_(), a, b)
    it = iter([0, 1])
    with pytest.raises(RuntimeError, match="rollback"):
        check_equivalent(lambda: a.fill_(next(it)), lambda: b.zero_(), a, b)
