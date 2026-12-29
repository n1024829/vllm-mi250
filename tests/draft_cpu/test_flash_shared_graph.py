import pytest
import torch

from vllm_cdna2.models.mistral5_flash.shared_graph import DIM, verify_pair


def test_only_shared_branch_can_change():
    control = torch.ones(DIM + 2)
    trial = control.clone()
    trial[-1] += 1e-4
    verify_pair(control, trial)
    trial[-1] = torch.inf
    with pytest.raises(ValueError, match="Nonfinite"):
        verify_pair(control, trial)
    trial = control.clone()
    trial[1] += 1e-4
    with pytest.raises(ValueError, match="Routed"):
        verify_pair(control, trial)
