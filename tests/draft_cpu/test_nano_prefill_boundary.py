import pytest
import torch

from vllm_cdna2.models.mistral5_nano import prefill_boundary as boundary


def test_peer_isolation_and_rollback_inputs():
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        boundary.run()
    finally:
        torch.set_num_threads(before)


def test_reject_nonfinite_and_byte_drift():
    x = torch.tensor([0.0])
    for invalid in (-x, x.double(), x[:, None], x + torch.nan):
        with pytest.raises(ValueError, match="test"):
            boundary.same("test", invalid, x)
    with pytest.raises(ValueError, match="order"):
        boundary.fixture("AA")
