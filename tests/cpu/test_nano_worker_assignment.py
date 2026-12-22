"""The qualification supervisor must never replace a site's visibility mask."""

import pytest

from vllm_cdna2.models.mistral5_nano import run_4k as runner


@pytest.mark.parametrize(
    "mask",
    [
        {"ROCR_VISIBLE_DEVICES": "3"},
        {"HIP_VISIBLE_DEVICES": "5"},
        {"GPU_DEVICE_ORDINAL": "4", "CUDA_VISIBLE_DEVICES": "0"},
        {"HIP_VISIBLE_DEVICES": "0", "ROCR_VISIBLE_DEVICES": "GPU-abc"},
    ],
)
def test_inherit_assignment(monkeypatch, mask):
    monkeypatch.setattr(runner.os, "environ", {"SLURM_JOB_ID": "123", **mask})
    env = runner.worker_environment()
    assert {k: v for k, v in env.items() if k.endswith(("VISIBLE_DEVICES", "DEVICE_ORDINAL"))} == mask
    assert runner.ENV["ROCR_VISIBLE_DEVICES"] == "0"


@pytest.mark.parametrize("env", [{"SLURM_JOB_ID": "123"}, {"ROCR_VISIBLE_DEVICES": ""}])
def test_no_assignment(monkeypatch, env):
    monkeypatch.setattr(runner.os, "environ", env)
    with pytest.raises(ValueError):
        runner.worker_environment()


def test_dedicated_launcher(monkeypatch):
    monkeypatch.setattr(runner.os, "environ", {})
    assert runner.worker_environment() == runner.ENV
