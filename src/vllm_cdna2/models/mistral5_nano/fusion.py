"""CPU-safe search space and explicit per-target Nano residual policy."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Writer:
    block: int
    warps: int

    @property
    def name(self):
        return f"b{self.block}w{self.warps}"

    def options(self):
        return dict(num_warps=self.warps, num_stages=1, enable_fp_fusion=False)


# Exact tiles only. Never permit a partial final store or an idle wave.
_GRID = (
    Writer(block, waves)
    for block in (64, 128, 256, 512, 1024)
    for waves in (1, 2, 4, 8)
    if waves * 64 <= block
)
WRITERS = {w.name: w for w in _GRID}


def parse_policy(value):
    if value == "off":
        return {}
    policy = {}
    for field in value.split(","):
        key, _, name = field.partition("=")
        if key not in ("c1", "c4") or int(key[1]) in policy or name not in WRITERS:
            raise ValueError("Expected VLLM_CDNA2_NANO_FUSION=off or unique c1/c4 writer assignments")
        policy[int(key[1])] = WRITERS[name]
    return policy


def select(policy, rows, batch):
    """Eager only. A single prompt tail can have exactly the same shape as decode."""
    if rows not in policy or batch is None:
        return None
    prefill = getattr(batch, "is_prefilling", None)
    if (
        prefill is None
        or prefill.shape != (rows,)
        or len(batch.table) != rows
        or batch.requests.shape != (rows,)
        or batch.slots.shape != (rows,)
        or batch.ends.shape != (rows,)
        or prefill.any().item()
    ):
        return None
    # The pinned prefill marker is on the host. Bound device synchronisation
    # to one small copy for the full forward, including all 72 writes.
    import torch

    live = torch.stack((batch.requests, batch.slots, batch.ends), dim=1).tolist()
    if any(req != i or slot < 0 or not 1 < end <= 4096 for i, (req, slot, end) in enumerate(live)):
        return None
    if len({slot for _, slot, _ in live}) != rows:
        return None
    return policy[rows]
