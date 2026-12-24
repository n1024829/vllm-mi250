"""Allocated two-MI210 diagnostic. No checkpoint, engine, or timing."""

import os
import re
from datetime import timedelta


def allocation(env):
    required = {
        "SLURM_JOB_PARTITION": "MI210",
        "SLURM_JOB_NUM_NODES": "1",
        "SLURM_GPUS_ON_NODE": "2",
        "SLURM_JOB_GPUS": "0,1",
        "ROCR_VISIBLE_DEVICES": "0,1",
        "WORLD_SIZE": "2",
        "LOCAL_WORLD_SIZE": "2",
    }
    masks = ("SLURM_STEP_GPUS", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")
    if (
        not re.fullmatch("[1-9][0-9]*", env.get("SLURM_JOB_ID", ""))
        or any(env.get(k) != v for k, v in required.items())
        or any(env.get(k, "0,1") != "0,1" for k in masks)
        or env.get("RANK") not in ("0", "1")
        or env.get("RANK") != env.get("LOCAL_RANK")
    ):
        raise RuntimeError("Expected two local MI210 ranks with unchanged visibility")
    return int(env["RANK"])


def check_device(torch, rank):
    if not torch.version.hip or torch.cuda.device_count() != 2:
        raise RuntimeError("Expected two visible ROCm devices")
    for index in range(2):
        props = torch.cuda.get_device_properties(index)
        if not re.search(r"\bMI210\b", props.name) or props.gcnArchName.split(":")[0] != "gfx90a":
            raise RuntimeError("Expected MI210 gfx90a")
    torch.cuda.set_device(rank)
    if torch.cuda.mem_get_info(rank)[0] < 4 * 2**30:
        raise RuntimeError("Insufficient free memory")
    torch.cuda.set_per_process_memory_fraction(0.03125, rank)


def exercise(torch, dist, rank):
    from vllm_cdna2.models.mistral5.mistral5_launch import OPTIONS
    from vllm_cdna2.models.mistral5_nano.ops import partial_w2

    # Expert zero only. Both nibbles encode +1. Alternating output rows
    # scale by one and two. The residual disappears if W2 rounds too soon.
    device = torch.device("cuda", rank)
    weights = torch.full((768, 1024), 0x22, dtype=torch.uint8, device=device)
    scales = torch.full((768, 64), 127, dtype=torch.uint8, device=device)
    scales[1::2] = 128
    x = torch.zeros((2, 2048), dtype=torch.bfloat16, device=device)
    x[0, 0] = 1 if rank == 0 else -1
    x[0, 1] = 1 / 256 if rank == 0 else 0
    x[1, -1] = 2 if rank == 0 else 4
    owners = torch.zeros(2, dtype=torch.int32, device=device)
    slots = torch.tensor([1, 0] + [-1] * 14, dtype=torch.int32, device=device)
    end = torch.tensor([16], dtype=torch.int32, device=device)
    factors = torch.tensor([1, 2], dtype=torch.float32).repeat(384)
    values = [1 + 1 / 256, 2] if rank == 0 else [-1, 4]
    local = torch.tensor(values, dtype=torch.float32)[:, None] * factors
    expected = torch.tensor([1 / 256, 6], dtype=torch.float32)[:, None] * factors
    for bm, grid in ((1, (2, 96)), (16, (1, 24))):
        out = torch.full((2, 768), float("nan"), dtype=torch.float32, device=device)
        partial_w2[grid](x, weights, scales, slots, owners, end, out, 2, BM=bm, **OPTIONS)
        if not torch.equal(out.cpu(), local):
            raise RuntimeError("Packed rank-local W2 mismatch")
        dist.all_reduce(out, op=dist.ReduceOp.SUM)
        if not torch.equal(out.cpu(), expected):
            raise RuntimeError("FP32 collective mismatch")
        dist.barrier()
        # A single short pipe write prevents interleaved markers from peers.
        os.write(1, f"Nano W2 parity rank={rank} BM={bm}\n".encode("ascii"))


def main():
    rank = allocation(os.environ)
    import torch
    import torch.distributed as dist

    check_device(torch, rank)
    from vllm_cdna2.runtime import check_version

    check_version()
    dist.init_process_group("nccl", timeout=timedelta(seconds=120))
    try:
        if dist.get_world_size() != 2 or dist.get_rank() != rank:
            raise RuntimeError("Unexpected process group")
        exercise(torch, dist, rank)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
