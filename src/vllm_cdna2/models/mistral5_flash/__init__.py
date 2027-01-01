"""CPU contract for Flash. No serving registration."""

from vllm_cdna2.models.mistral5.mistral5 import fixture

# Single-row, chronological Flash attention in the aligned target replay.
MAX_ALIGNED_POSITIONS = 10


def snapshot(*, draft=False):
    """Validate the Flash target and, optionally, its draft inventory."""
    return fixture("flash", draft=draft)
