from pathlib import Path

import pytest

from vllm_cdna2.io import read
from vllm_cdna2.models.inkling2_mini import expert_gpu


@pytest.mark.parametrize("trial", read(Path(__file__).parents[1]/"helpers/expert-cases.json"),
                         ids=lambda job: f"{job['model'].split('/')[-1]}-{job['format']}")
def test_grouped_expert_path(gfx90a, trial, tmp_path):
    torch, _ = gfx90a
    assert expert_gpu.screen(torch, trial, tmp_path)["verdict"] == "provisional"

pytestmark=pytest.mark.architecture
