import pytest
import torch

from vllm_cdna2.models.mistral5 import mistral5 as model
from vllm_cdna2.models.mistral5_flash.gdp_graph import compare, validate


def test_flash_layout_and_decay():
    cfg = model.fixture("flash")[0]["config"]
    validate(cfg)
    for change in (dict(n_qk_heads=24), dict(decay={"lower_bound": None})):
        with pytest.raises(ValueError):
            validate(cfg | {"gdp": cfg["gdp"] | change})


def test_each_residual_and_state_row_checked():
    ref = [torch.ones(1, 3, 16), torch.ones(3, 8), torch.ones(4, 8, 16)]
    assert compare(ref, ref)["state"]["max_relative_l2"] == 0
    for i in range(3):
        changed = [t.clone() for t in ref]
        changed[i].view(-1, changed[i].shape[-1])[0] *= 1.02
        with pytest.raises(ValueError):
            compare(changed, ref)
