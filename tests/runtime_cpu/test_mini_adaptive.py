import os
import subprocess
import sys


def test_tiled_mini_reader():
    subprocess.run(
        [sys.executable, "-m", "tests.helpers.mini_adaptive"],
        check=True,
        env={**os.environ, "TRITON_INTERPRET": "1"},
        timeout=240,
    )
