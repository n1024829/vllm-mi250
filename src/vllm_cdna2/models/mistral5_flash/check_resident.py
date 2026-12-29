"""Measure resident TP8 weights on one MI210, one rank at a time."""

import argparse
import json
import time
from contextlib import closing
from pathlib import Path

import torch

from vllm_cdna2.models.mistral5_flash.resident import RANKS, Checkpoint


@torch.inference_mode()
def measure(checkpoint, rank):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    weights = checkpoint.load(rank, "cuda", verify=True)
    torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    free, total = torch.cuda.mem_get_info()
    return dict(
        rank=rank,
        verified_load_seconds=elapsed,
        tensors=checkpoint.count,
        buffers=len(weights),
        bytes=sum(t.nbytes for t in weights.values()),
        allocated=torch.cuda.memory_allocated(),
        peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
        free=free,
        total=total,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--rank", type=int, choices=range(RANKS))
    args = cli.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1 or "MI210" not in torch.cuda.get_device_name():
        raise RuntimeError("Expected one MI210")
    start = time.monotonic()
    with closing(Checkpoint(args.root)) as checkpoint:
        print(json.dumps(dict(authentication_seconds=time.monotonic() - start)), flush=True)
        for rank in range(RANKS) if args.rank is None else [args.rank]:
            print(json.dumps(measure(checkpoint, rank)), flush=True)
