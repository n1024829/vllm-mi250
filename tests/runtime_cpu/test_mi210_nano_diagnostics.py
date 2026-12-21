"""Offline execution of the 256/257 arithmetic fixture in the pinned Triton interpreter."""

import os
import subprocess
import sys


def test_poisoned_scores():
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            """
import torch
from scripts.mi210_nano_diagnostics import compare, scores

def run(enabled):
    return scores(torch, enabled, "cpu")

assert compare(torch, "scores", run, lambda **kwargs: None)
""",
        ],
        env={**os.environ, "TRITON_INTERPRET": "1"},
        timeout=180,
        check=True,
    )
