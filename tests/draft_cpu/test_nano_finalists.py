import pytest
import torch

from vllm_cdna2.models.mistral5_nano.finalist_device import Arm, exact


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_bit_parity_and_unwritten_scratch(dtype):
    reference = {"gdp": torch.tensor([1.0, 0.0], dtype=dtype)}
    actual = {"gdp": reference["gdp"].clone()}
    exact(actual, reference)
    actual["gdp"][1] = -0.0
    with pytest.raises(ValueError, match="bit mismatch"):
        exact(actual, reference)
    actual["gdp"].copy_(reference["gdp"])
    incomplete = Arm([lambda: actual["gdp"][0].fill_(1)], actual, reference, lambda: None)
    with pytest.raises(ValueError, match="Nonfinite"):
        incomplete.check()
    reference["gdp"][1] = torch.inf
    with pytest.raises(ValueError, match="Nonfinite"):
        exact(reference, reference)
