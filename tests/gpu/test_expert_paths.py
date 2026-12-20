import pytest

from cdna2 import expert_gpu
from cdna2.plan import make_queue


@pytest.mark.parametrize("trial", [job for job in make_queue({"gpu_ids": [0]}) if job["kind"] == "experts"],
                         ids=lambda job: f"{job['model'].split('/')[-1]}-{job['format']}")
def test_grouped_expert_path(gfx90a, trial, tmp_path):
    torch, _ = gfx90a
    assert expert_gpu.screen(torch, trial, tmp_path)["verdict"] == "provisional"
