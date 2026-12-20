import subprocess
import sys
from pathlib import Path

import pytest

from vllm_cdna2.runtime import check_version


@pytest.mark.parametrize("module", ["review_compile", "review_interpreter"])
def test_triton_offline(module):
    # The interpreter mutates the Triton import mode for the entire process.
    check_version()
    helpers = Path(__file__).resolve().parents[1] / "helpers"
    subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--confcutdir", str(helpers), str(helpers / f"{module}.py")],
        check=True,
        timeout=180,
    )
