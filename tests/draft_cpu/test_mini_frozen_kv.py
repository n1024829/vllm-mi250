from types import SimpleNamespace as NS

import pytest
import torch

from tests.helpers.mini_frozen_kv import branch, pages


def test_frozen_page_selection():
    assert pages(15, 64) == (15, 15)
    assert pages(128, 64) == (64, 64)
    assert pages(191, 64) == (64, 64)
    assert pages(255, 64) == (64, 128)
    assert pages(262144, 4096) == (4096, 258048)
    with pytest.raises(ValueError):
        pages(512, 33)


@pytest.mark.parametrize("arm", ("bf16", "v8", "kv8", "late4"))
def test_frozen_pages_are_private_and_full_only(arm):
    def new():
        return torch.ones((1, 8, 193, 128), dtype=torch.bfloat16)

    visits = [0, 1, 3, 4, 5, 6, 7, 8]
    source = NS(layers=[NS(keys=new(), values=new()) for _ in range(9)])

    def mark(x, mode):
        assert mode == "int8"
        return torch.zeros_like(x)

    result = branch(source, visits, pages(193, 64), arm, mark)
    for i, (old, trial) in enumerate(zip(source.layers, result.layers, strict=True)):
        assert old.keys.all() and old.values.all()
        for side in ("keys", "values"):
            actual = getattr(trial, side)
            assert actual[:, :, :64].all() and actual[:, :, 128:].all()
            changed = (i in visits and (arm == "kv8" or (arm == "v8" and side == "values")
                                        or (arm == "late4" and i in visits[-4:])))
            assert torch.all(actual[:, :, 64:128] == int(not changed))
